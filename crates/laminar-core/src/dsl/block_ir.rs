//! Typed Mid-Level Tile/Block IR (`BlockIr`) for Laminar.
//!
//! `BlockIr` sits between Laminar's high-level declarative operator descriptors
//! (`ScalarKernelSpec`, `UtilitySpec`, `DflashSpec`, `MoeSpec`, ...) and thin backend printers
//! (CUDA C++, Apple Metal MSL, Vulkan GLSL 4.60, Intel Level Zero OpenCL-C, C++20 CPU SIMD,
//! and Keel SSA IR).
//!
//! ## Key Structural Safety Invariants
//!
//! 1. **Type-Level Barrier Legality (`BlockStmt` vs `LaneStmt`)**:
//!    CTA-collective operations (`Sync`, `BlockReduce`, `AsyncCopy`, `MmaTile`, `Pdl`,
//!    `UniformEarlyReturn`) exist **only** on [`BlockStmt`]. Per-lane control-flow wrappers
//!    ([`BlockStmt::LanePredicated`], [`BlockStmt::LaneIf`], [`BlockStmt::LaneFor`]) accept
//!    strictly `Vec<LaneStmt>`, making divergent CTA barriers **syntactically unrepresentable**.
//! 2. **Structured ABI (`KernelAbi`)**:
//!    Every [`BlockKernel`] carries a strongly-typed [`KernelAbi`], eliminating swapped
//!    `(type, name)` tuples and duplicated ABI conversion logic across backends.
//! 3. **Typed Memory-Model & Barrier Metadata**:
//!    [`SyncOp`] carries [`SynthesizedBarrier`] populated deterministically by Pass 2
//!    (`synthesize_memory_barriers`), guaranteeing Vulkan `memoryBarrierShared()` /
//!    `groupMemoryBarrier()`, Metal `mem_flags::mem_threadgroup`, and CUDA `cp.async` waits
//!    cannot be forgotten by backend printers.
//! 4. **Proof-Carrying Alignment, Quantized Access, and Tensor-Core Tail Guards**:
//!    [`VecLoadStore`], [`AsyncCopyOp::Copy`], [`BlockQuantAccess`], and [`MmaTileOp`] carry
//!    explicit [`AlignProof`], [`QuantDecodeMode`], and [`MmaTailGuard`] descriptors verified
//!    by Pass 3 (`verify_alignment_bounds_and_codecs`).

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::dsl::{
    abi::KernelAbi,
    memory_model::{AccessScope, MetalMemFlags, VulkanMemoryBarrier},
    schedule::PdlPolicy,
    spec::QuantEncoding,
};

/// Scalar primitive types supported in `BlockIr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScalarType {
    /// Boolean predicate (`bool` in GPU C/MSL/GLSL, `i8` 0/1 in Keel IR).
    Bool,
    /// Signed 8-bit integer (`int8_t` / `char` / `i8`).
    I8,
    /// Unsigned 8-bit integer (`uint8_t` / `uchar` / `i8`).
    U8,
    /// FP8 E4M3 floating-point (`uint8_t` / `uchar` storage, IEEE-like 1.4.3 format).
    Fp8E4m3,
    /// Signed 16-bit integer (`int16_t` / `short` / `i16`).
    I16,
    /// Unsigned 16-bit integer (`uint16_t` / `ushort` / `i16`).
    U16,
    /// Signed 32-bit integer (`int` / `i32`).
    I32,
    /// Unsigned 32-bit integer (`uint32_t` / `uint` / `i32`).
    U32,
    /// Signed 64-bit integer (`int64_t` / `long` / `i64`).
    I64,
    /// Unsigned 64-bit integer (`uint64_t` / `ulong` / `i64`).
    U64,
    /// IEEE 754 binary16 (`__half` / `half` / `f16`).
    F16,
    /// Brain floating-point 16 (`__nv_bfloat16` / `bfloat` / `bf16`).
    Bf16,
    /// IEEE 754 binary32 (`float` / `f32`).
    F32,
    /// IEEE 754 binary64 (`double` / `f64`).
    F64,
}

impl ScalarType {
    /// Storage width in bytes of one element of this scalar type.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Bool | Self::I8 | Self::U8 | Self::Fp8E4m3 => 1,
            Self::I16 | Self::U16 | Self::F16 | Self::Bf16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    /// Returns `true` if this type is an unsigned integer.
    #[must_use]
    pub const fn is_unsigned_int(self) -> bool {
        matches!(self, Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }

    /// Returns `true` if this type is a signed integer.
    #[must_use]
    pub const fn is_signed_int(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    /// Returns `true` if this type is an integer (signed or unsigned).
    #[must_use]
    pub const fn is_int(self) -> bool {
        self.is_signed_int() || self.is_unsigned_int()
    }

    /// Returns `true` if this type is a floating-point scalar.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(
            self,
            Self::Fp8E4m3 | Self::F16 | Self::Bf16 | Self::F32 | Self::F64
        )
    }

    /// Maps a [`QuantEncoding`] storage element into its corresponding [`ScalarType`].
    #[must_use]
    pub const fn from_quant_encoding(enc: QuantEncoding) -> Self {
        match enc {
            QuantEncoding::F64 => Self::F64,
            QuantEncoding::F32 => Self::F32,
            QuantEncoding::Bf16 => Self::Bf16,
            QuantEncoding::F16 => Self::F16,
            QuantEncoding::I32 => Self::I32,
            QuantEncoding::U32 | QuantEncoding::Int4G64 => Self::U32,
            QuantEncoding::I64 => Self::I64,
            QuantEncoding::U64 => Self::U64,
            QuantEncoding::Int8 => Self::I8,
            QuantEncoding::U16 => Self::U16,
            QuantEncoding::U8
            | QuantEncoding::Fp8E4m3
            | QuantEncoding::Mxfp8
            | QuantEncoding::Nvfp4
            | QuantEncoding::Int4G32 => Self::U8,
        }
    }
}

/// Value or container type in `BlockIr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockType {
    /// Single scalar value.
    Scalar(ScalarType),
    /// Fixed-lane packed SIMD/vector register (e.g. `float4`, `uint4`).
    Vector {
        /// Element scalar type.
        elem: ScalarType,
        /// Lane count (`2`, `4`, `8`).
        lanes: u8,
    },
    /// Thread-private fixed-size register/stack array (e.g. `float blk[16]`).
    Array {
        /// Element scalar type.
        elem: ScalarType,
        /// Static element count.
        len: usize,
    },
    /// Register-resident cooperative warp/CTA matrix accumulator fragment (e.g. `16x16 f32`).
    TileFragment {
        /// Accumulator element scalar type (typically `ScalarType::F32`).
        elem: ScalarType,
        /// Static tile row dimension.
        rows: u8,
        /// Static tile column dimension.
        cols: u8,
    },
}

impl BlockType {
    /// Convenience constructor for a scalar [`BlockType`].
    #[must_use]
    pub const fn scalar(ty: ScalarType) -> Self {
        Self::Scalar(ty)
    }

    /// Total storage size in bytes.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Scalar(s) => s.byte_size(),
            Self::Vector { elem, lanes } => elem.byte_size() * (lanes as usize),
            Self::Array { elem, len } => elem.byte_size() * len,
            Self::TileFragment { elem, rows, cols } => {
                elem.byte_size() * (rows as usize) * (cols as usize)
            }
        }
    }
}

/// Hardware address space for loads, stores, and memory barriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemSpace {
    /// Device global memory / Metal `device` / Vulkan SSBO `buffer`.
    Global,
    /// CTA `__shared__` / Metal `threadgroup` / Vulkan workgroup `shared`.
    Shared,
    /// Thread-private register or local array (`thread` / stack slot).
    Register,
    /// Read-only parameter / constant cache (`__constant__` / `constant` / `push_constant`).
    Constant,
}

/// Static CTA shared-memory / threadgroup allocation declared on a [`BlockKernel`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SharedAlloc {
    /// Symbol name in emitted shaders and `CtaMemoryModel` diagnostics.
    pub name: String,
    /// Element scalar type.
    pub elem_ty: ScalarType,
    /// Number of elements in the array.
    pub count: usize,
    /// Byte offset inside CTA shared memory (used by Pass 4 overlap checks).
    pub offset_bytes: usize,
    /// Required alignment in bytes (default: natural element alignment).
    pub align_bytes: usize,
    /// Optional compile-time constant initializer table (e.g. 16-entry `f16` `E2M1` LUT
    /// `kE2M1Q`) cooperatively loaded into CTA shared/threadgroup memory on kernel entry
    /// followed by a CTA barrier before any body statement runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub init_values: Option<Vec<f64>>,
}

impl SharedAlloc {
    /// Creates a new [`SharedAlloc`] with natural element alignment.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        elem_ty: ScalarType,
        count: usize,
        offset_bytes: usize,
    ) -> Self {
        let align_bytes = elem_ty.byte_size().max(4);
        Self {
            name: name.into(),
            elem_ty,
            count,
            offset_bytes,
            align_bytes,
            init_values: None,
        }
    }

    /// Creates a statically initialized CTA shared/threadgroup LUT or small tile
    /// (cooperatively loaded by CTA threads on entry + CTA barrier).
    #[must_use]
    pub fn with_init_values(
        name: impl Into<String>,
        elem_ty: ScalarType,
        values: Vec<f64>,
        offset_bytes: usize,
    ) -> Self {
        let count = values.len();
        let align_bytes = elem_ty.byte_size().max(4);
        Self {
            name: name.into(),
            elem_ty,
            count,
            offset_bytes,
            align_bytes,
            init_values: Some(values),
        }
    }

    /// Total allocation size in bytes.
    #[must_use]
    pub const fn size_bytes(&self) -> usize {
        self.elem_ty.byte_size() * self.count
    }
}

/// Thread uniformity lattice: `CtaUniform < WarpUniform < LaneVarying`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Uniformity {
    /// Identical value across all threads in the CTA / workgroup / threadgroup.
    CtaUniform = 0,
    /// Identical value across all lanes within each warp / simdgroup / subgroup.
    WarpUniform = 1,
    /// May vary arbitrarily across individual lanes/threads.
    LaneVarying = 2,
}

impl Uniformity {
    /// Lattice join (least upper bound).
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        if (self as u8) >= (other as u8) {
            self
        } else {
            other
        }
    }
}

/// Hardware execution & visibility scope of a [`SyncOp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncScope {
    /// Single warp (32) / simdgroup / subgroup.
    Warp,
    /// Full CTA / threadgroup / workgroup.
    Cta,
    /// CUDA Thread Block Cluster (`cluster.sync()`).
    Cluster,
    /// Device-wide memory fence (`__threadfence()`).
    Device,
}

/// Execution vs memory-visibility requirement on a [`SyncOp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncKind {
    /// Execution barrier only (no memory visibility requested by IR author).
    ExecOnly,
    /// Memory ordering fence only (no execution rendezvous).
    MemOnly,
    /// Full execution rendezvous + memory visibility barrier.
    ExecAndMem,
}

/// Backend-specific barrier metadata synthesized deterministically by Pass 2
/// (`synthesize_memory_barriers`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SynthesizedBarrier {
    /// Vulkan GLSL memory barrier to emit immediately before `barrier()`.
    pub vulkan_mem: VulkanMemoryBarrier,
    /// Apple Metal `mem_flags` for `threadgroup_barrier` / `simdgroup_barrier`.
    pub metal_flags: MetalMemFlags,
    /// When `Some(n)`, CUDA printer emits `cp.async.commit_group` + `cp.async.wait_group(n)`
    /// ahead of `__syncthreads()` to drain pending async copies.
    pub cuda_drain_async_groups: Option<u32>,
}

impl Default for SynthesizedBarrier {
    fn default() -> Self {
        Self {
            vulkan_mem: VulkanMemoryBarrier::None,
            metal_flags: MetalMemFlags::None,
            cuda_drain_async_groups: None,
        }
    }
}

/// Structured synchronization operation in `BlockIr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SyncOp {
    /// Barrier execution scope.
    pub scope: SyncScope,
    /// Primary memory space synchronized by this barrier.
    pub mem_space: MemSpace,
    /// Execution/memory barrier kind.
    pub kind: SyncKind,
    /// Backend-specific flags synthesized by Pass 2.
    pub synthesized: SynthesizedBarrier,
}

impl SyncOp {
    /// Constructs a CTA shared-memory barrier with default (pre-Pass-2) synthesized metadata.
    #[must_use]
    pub const fn cta_shared() -> Self {
        Self {
            scope: SyncScope::Cta,
            mem_space: MemSpace::Shared,
            kind: SyncKind::ExecAndMem,
            synthesized: SynthesizedBarrier {
                vulkan_mem: VulkanMemoryBarrier::None,
                metal_flags: MetalMemFlags::None,
                cuda_drain_async_groups: None,
            },
        }
    }

    /// Constructs an execution-only CTA barrier (Pass 2 upgrades memory flags if shared/global is dirty).
    #[must_use]
    pub const fn cta_exec_only() -> Self {
        Self {
            scope: SyncScope::Cta,
            mem_space: MemSpace::Shared,
            kind: SyncKind::ExecOnly,
            synthesized: SynthesizedBarrier {
                vulkan_mem: VulkanMemoryBarrier::None,
                metal_flags: MetalMemFlags::None,
                cuda_drain_async_groups: None,
            },
        }
    }
}

/// Alignment proof attached to wide vector loads/stores and `cp.async` bulk copies.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlignProof {
    /// Proven at compile time that the byte offset is a multiple of `bytes`.
    StaticMultiple(usize),
    /// Proven via an active dominating runtime guard (`(expr & (alignment - 1)) == 0`).
    RuntimeGuarded {
        /// Required byte alignment (power of two, e.g. 4, 8, 16).
        alignment: usize,
        /// Guarded variable or expression identifier checked in dominating control flow.
        guard_expr: String,
    },
    /// No alignment proof (only valid for scalar accesses of natural element width).
    Unaligned,
}

/// Vectorized load or store operation with explicit [`AlignProof`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VecLoadStore {
    /// Diagnostic label.
    pub label: String,
    /// Target memory space.
    pub space: MemSpace,
    /// Buffer symbol name.
    pub buf: String,
    /// Element scalar type.
    pub elem_ty: ScalarType,
    /// Number of packed elements (`2`, `4`, `8`).
    pub lanes: u8,
    /// Base element index in `buf` (in units of `elem_ty`).
    pub index: BlockExpr,
    /// Value expression for stores (`None` for loads).
    pub value: Option<BlockExpr>,
    /// Proof that `index * elem_ty.byte_size()` satisfies `lanes * elem_ty.byte_size()` alignment.
    pub align: AlignProof,
}

impl VecLoadStore {
    /// Total access width in bytes.
    #[must_use]
    pub const fn access_bytes(&self) -> usize {
        self.elem_ty.byte_size() * (self.lanes as usize)
    }
}

/// Asynchronous global-to-shared memory copy operations (CUDA `cp.async` / TMA proxy).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[expect(
    clippy::large_enum_variant,
    reason = "AsyncCopyOp::Copy holds two inline index expressions for ergonomic construction and matching."
)]
pub enum AsyncCopyOp {
    /// Copy `bytes` (4, 8, or 16) from global memory to a declared [`SharedAlloc`].
    Copy {
        /// Diagnostic label.
        label: String,
        /// Destination shared-memory allocation name.
        dst_shared: String,
        /// Element index inside `dst_shared`.
        dst_index: BlockExpr,
        /// Source global buffer parameter name.
        src_global: String,
        /// Element index inside `src_global`.
        src_index: BlockExpr,
        /// Width in bytes (`4`, `8`, or `16`).
        bytes: usize,
        /// Alignment proof (16-byte required for `bytes >= 16`).
        align: AlignProof,
    },
    /// Commit all preceding async copies into a waitable group (`cp.async.commit_group`).
    CommitGroup,
    /// Wait until at most `pending` committed async-copy groups remain in flight.
    WaitGroup {
        /// Maximum in-flight committed groups (`0` drains all groups).
        pending: u32,
    },
}

/// Safe quantized nibble/block decode strategy.
///
/// By construction, the FP16 fast-math overflow anti-pattern (`* 16384.0h`) is **unrepresentable**.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantDecodeMode {
    /// Exact IEEE-754 FP16 bit construction (`e2m1_u16_to_h4`) safe under `MTLMathModeFast`.
    BitConstructF16,
    /// Exact 16-entry FP32 LUT decode (`E2M1_LUT[nib] * scale`).
    LutF32,
    /// Hardware Blackwell PTX (`cvt.rn.f16x2.e2m1x2`) with exact software fallback on Ada/Metal/Vulkan/Keel.
    HardwarePtxWithFallback,
}

/// Bounds-checked block-quantized element decode (e.g. NVFP4 block-16 or MXFP4 block-32).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlockQuantAccess {
    /// Diagnostic label.
    pub label: String,
    /// Quantized format (`QuantEncoding::Nvfp4`, `QuantEncoding::Mxfp8`, `QuantEncoding::Int4G32`, ...).
    pub format: QuantEncoding,
    /// Packed quantized data buffer parameter name.
    pub data_buf: String,
    /// Block scale buffer parameter name.
    pub scale_buf: String,
    /// Optional row/tensor outer scale multiplier (e.g. NVFP4 `gs2`).
    pub outer_scale: Option<Box<BlockExpr>>,
    /// Base offset into `data_buf` (in bytes).
    pub data_base: Box<BlockExpr>,
    /// Base offset into `scale_buf` (in scale elements).
    pub scale_base: Box<BlockExpr>,
    /// Block index being read (must be proven `< n_blocks`).
    pub block_index: Box<BlockExpr>,
    /// Total number of blocks in this row/dimension (must be non-trivial).
    pub n_blocks: Box<BlockExpr>,
    /// Element index within the block (`0..16` for NVFP4, `0..32` for MXFP4).
    pub elem_in_block: Box<BlockExpr>,
    /// Safe decode strategy.
    pub decode_mode: QuantDecodeMode,
    /// `true` when the access is explicitly predicated (`block_index < n_blocks ? load : 0.0`).
    pub predicated: bool,
}

/// Source memory domain for an [`MmaTileOp`] operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MmaSourceKind {
    /// Operand is staged in bounded CTA shared/threadgroup memory.
    SharedTile,
    /// Operand is read directly from a device tensor (e.g. Metal 4 `matmul2d` `tensor<device ...>`).
    DeviceTensor,
}

/// Tail-extent safety guard for tensor-core / matrix-unit tiles.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MmaTailGuard {
    /// Tile extent is statically guaranteed full (invalid for `DeviceTensor` inside dynamic/ring loops).
    StaticallyFull,
    /// Guarded by a CTA-uniform condition with a non-empty fallback for partial/wrapping tail steps.
    UniformGuarded {
        /// CTA-uniform predicate proving full, contiguous extent.
        guard_cond: BlockExpr,
        /// Fallback statements executed when `guard_cond` is false.
        tail_fallback: Vec<BlockStmt>,
    },
}

/// Optional direct device-memory output destination for [`TileMmaCompute`].
///
/// When present, the MMA result is written directly from register / Metal 4 `c_coop` fragments
/// to global `dst_buf`, eliminating the `c_shared` threadgroup round-trip and trailing CTA barrier.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TileMmaDirectDst {
    /// Target global output buffer name.
    pub dst_buf: String,
    /// Output element scalar type (`F32`, `Bf16`, or `F16`).
    pub dst_ty: ScalarType,
    /// Row stride (leading dimension) of `dst_buf` in elements (`CtaUniform`).
    pub ldc: BlockExpr,
    /// Base element offset into `dst_buf` (`CtaUniform`).
    pub c_offset: BlockExpr,
    /// When `true`, adds into existing `dst_buf` values (`+=`); when `false`, overwrites (`=`).
    pub add_inplace: bool,
}

/// First-class tile matrix multiply-accumulate compute payload lowered natively per backend:
/// `c_shared[0..m_valid, 0..n_valid] (+)= A[0..m_valid, 0..K] @ B^T` (or `@ B` when
/// `!transpose_b`).
///
/// - **Apple Metal 4 (`__METAL_VERSION__ >= 400 && __HAVE_TENSOR__`)**:
///   lowers directly to `mpp::tensor_ops::matmul2d` + direct `c_coop` -> `device` write when
///   `direct_dst` is `Some(...)`, or `c_coop` -> `c_shared` otherwise!
/// - **Apple Metal 3 / CUDA / Vulkan / Level Zero / CPU / Keel / WGSL**:
///   lowers to deterministic CTA cooperative tiled FMA across all lanes.
/// - **`eval_block_ir`**: executes exact `F32` / `F64` reference matrix multiply-accumulate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TileMmaCompute {
    /// Destination CTA [`SharedAlloc`] accumulator (`ScalarType::F32`, length `>= m * n`).
    /// Ignored when `direct_dst` is `Some(...)`.
    pub c_shared: String,
    /// Optional direct device-memory destination (skips `c_shared` round-trip & barrier on Metal 4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direct_dst: Option<TileMmaDirectDst>,
    /// Element scalar type of operand A (`Bf16`, `F16`, or `F32`).
    pub a_ty: ScalarType,
    /// Element scalar type of operand B (`Bf16`, `F16`, or `F32`).
    pub b_ty: ScalarType,
    /// `true` when B is `[N, K]` row-major (`A @ B^T`); `false` when B is `[K, N]` (`A @ B`).
    pub transpose_b: bool,
    /// Leading dimension (row stride in elements) of A.
    pub lda: BlockExpr,
    /// Leading dimension (row stride in elements) of B.
    pub ldb: BlockExpr,
    /// Base element offset into `a_buf`.
    pub a_offset: BlockExpr,
    /// Base element offset into `b_buf`.
    pub b_offset: BlockExpr,
    /// Effective valid rows (`<= m`) for safe tail clamping.
    pub m_valid: BlockExpr,
    /// Effective valid columns (`<= n`) for safe tail clamping.
    pub n_valid: BlockExpr,
    /// When `true`, overwrites `c_shared` (`=`); when `false`, accumulates (`+=`).
    pub zero_init_c: bool,
}

/// Tensor-core / cooperative-matrix / Metal 4 `matmul2d` tile operation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MmaTileOp {
    /// Diagnostic label.
    pub label: String,
    /// Tile M dimension.
    pub m: u32,
    /// Tile N dimension.
    pub n: u32,
    /// Tile K dimension.
    pub k: u32,
    /// Operand A source domain.
    pub a_src: MmaSourceKind,
    /// Operand B source domain.
    pub b_src: MmaSourceKind,
    /// Operand A buffer name.
    pub a_buf: String,
    /// Operand B buffer name.
    pub b_buf: String,
    /// `true` when executed inside a dynamic-length or ring-wrapping loop.
    pub in_dynamic_loop: bool,
    /// Optional first-class tile MMA compute lowering (`matmul2d` on Metal 4, cooperative
    /// tiled FMA on Metal 3 / CUDA / Vulkan / L0 / CPU / Keel, exact FP64 in `eval_block_ir`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute: Option<Box<TileMmaCompute>>,
    /// Optional fast-path tile statements emitted when the tile extent is full (or under `guard_cond`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fast_body: Vec<BlockStmt>,
    /// Tail-extent safety guard verified by Pass 3.
    pub tail_guard: MmaTailGuard,
}

/// Shared-memory swizzle layout eliminating bank conflicts on 2D tile loads and stores.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SwizzleMode {
    /// Linear unswizzled row-major layout (`col`).
    #[default]
    None,
    /// Bank-conflict-free XOR swizzle:
    /// `col ^ (((row >> base) & ((1 << bits) - 1)) << shift)`.
    Xor {
        /// Number of row bits masked into the XOR pattern (`<= 4`).
        bits: u8,
        /// Row right-shift before masking.
        base: u8,
        /// Column/offset left-shift applied to the masked row bits (`>= 1`).
        shift: u8,
    },
}

impl SwizzleMode {
    /// Computes the swizzled column coordinate:
    /// `col ^ (((row >> base) & ((1 << bits) - 1)) << shift)`.
    #[must_use]
    pub const fn apply_col(self, row: usize, col: usize) -> usize {
        match self {
            Self::None => col,
            Self::Xor { bits, base, shift } => {
                let mask = (1usize << (bits as u32)) - 1;
                col ^ (((row >> (base as u32)) & mask) << (shift as u32))
            }
        }
    }

    /// Computes the swizzled linear element offset inside a 2D tile of stride `stride`:
    /// `(row * stride + col) ^ (((row >> base) & ((1 << bits) - 1)) << shift)`.
    ///
    /// Identical to `row * stride + self.apply_col(row, col)` whenever `stride` is a
    /// multiple of `1 << (bits + shift)`, while remaining bijective and strictly in-bounds
    /// within `[0, rows * stride)` for compact power-of-two tile strides (e.g. `stride = 16`
    /// with `Xor { bits: 3, base: 0, shift: 3 }`).
    #[must_use]
    pub const fn apply_offset(self, row: usize, col: usize, stride: usize) -> usize {
        match self {
            Self::None => row * stride + col,
            Self::Xor { bits, base, shift } => {
                let mask = (1usize << (bits as u32)) - 1;
                let xor_bits = ((row >> (base as u32)) & mask) << (shift as u32);
                (row * stride + col) ^ xor_bits
            }
        }
    }
}

/// Cooperative CTA 2D tile transfer between `Global` and `Shared` memory with optional
/// XOR bank-conflict swizzling and bounds-guarded zero-fill.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CopyTileOp {
    /// Diagnostic label.
    pub label: String,
    /// Source address space (`MemSpace::Global` or `MemSpace::Shared`).
    pub src_space: MemSpace,
    /// Source buffer or shared-allocation name.
    pub src_buf: String,
    /// Base element offset in `src_buf` (`CtaUniform`).
    pub src_offset: BlockExpr,
    /// Source row stride in elements (`CtaUniform`).
    pub src_stride: BlockExpr,
    /// Destination address space (`MemSpace::Shared` or `MemSpace::Global`).
    pub dst_space: MemSpace,
    /// Destination buffer or shared-allocation name.
    pub dst_buf: String,
    /// Base element offset in `dst_buf` (`CtaUniform`).
    pub dst_offset: BlockExpr,
    /// Destination row stride in elements (`CtaUniform`).
    pub dst_stride: BlockExpr,
    /// Element scalar type.
    pub elem_ty: ScalarType,
    /// Static tile height in rows.
    pub rows: u32,
    /// Static tile width in columns.
    pub cols: u32,
    /// Shared-memory swizzle mode applied on the `MemSpace::Shared` side.
    pub swizzle: SwizzleMode,
    /// Alignment proof attached to the tile copy.
    pub align: AlignProof,
    /// Optional CTA-uniform valid row count (`r < row_limit`; OOB rows are zero-filled on `Shared` dst).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_limit: Option<BlockExpr>,
    /// Optional CTA-uniform valid column count (`c < col_limit`; OOB cols are zero-filled on `Shared` dst).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub col_limit: Option<BlockExpr>,
}

/// Persistent-accumulator tile MMA: `acc += A_tile * B_tile^T` (when `b_transposed`) or
/// `acc += A_tile * B_tile` (when `!b_transposed`), reading `A` and `B` from `Shared` buffers
/// (respecting `a_swizzle` and `b_swizzle`) and accumulating directly into a register-resident
/// [`BlockType::TileFragment`] across K-loop iterations with zero shared-memory round-trips.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MmaAccumOp {
    /// Diagnostic label.
    pub label: String,
    /// Register-resident [`BlockType::TileFragment`] accumulator name (declared via `FragZero`).
    pub acc: String,
    /// Shared-memory buffer name for operand A.
    pub a_buf: String,
    /// Base element offset inside `a_buf` (`CtaUniform`).
    pub a_offset: BlockExpr,
    /// Row stride of A in elements (`CtaUniform`).
    pub a_stride: BlockExpr,
    /// Shared-memory swizzle layout of operand A.
    pub a_swizzle: SwizzleMode,
    /// Element scalar type of operand A (`Bf16`, `F16`, or `F32`).
    pub a_ty: ScalarType,
    /// Shared-memory buffer name for operand B.
    pub b_buf: String,
    /// Base element offset inside `b_buf` (`CtaUniform`).
    pub b_offset: BlockExpr,
    /// Row stride of B in elements (`CtaUniform`).
    pub b_stride: BlockExpr,
    /// Shared-memory swizzle layout of operand B.
    pub b_swizzle: SwizzleMode,
    /// Element scalar type of operand B (`Bf16`, `F16`, or `F32`).
    pub b_ty: ScalarType,
    /// When `true`, B is `[n, k]` row-major (`A @ B^T`); when `false`, B is `[k, n]` (`A @ B`).
    pub b_transposed: bool,
    /// Tile M dimension (must match `acc.rows`).
    pub m: u8,
    /// Tile N dimension (must match `acc.cols`).
    pub n: u8,
    /// Tile K dimension.
    pub k: u8,
}

/// Stores a register-resident [`BlockType::TileFragment`] out to `Global` or `Shared` memory.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FragStoreOp {
    /// Diagnostic label.
    pub label: String,
    /// Source [`BlockType::TileFragment`] variable name (declared via `FragZero`).
    pub src: String,
    /// Destination address space (`MemSpace::Global` or `MemSpace::Shared`).
    pub dst_space: MemSpace,
    /// Destination buffer or shared-allocation name.
    pub dst_buf: String,
    /// Base element offset inside `dst_buf` (`CtaUniform`).
    pub dst_offset: BlockExpr,
    /// Destination row stride in elements (`CtaUniform`).
    pub dst_stride: BlockExpr,
    /// Tile M dimension (must match `src.rows`).
    pub m: u8,
    /// Tile N dimension (must match `src.cols`).
    pub n: u8,
    /// Destination element scalar type (`F32`, `Bf16`, or `F16`).
    pub dst_ty: ScalarType,
    /// Optional CTA-uniform valid row count (`r < row_limit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_limit: Option<BlockExpr>,
    /// Optional CTA-uniform valid column count (`c < col_limit`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub col_limit: Option<BlockExpr>,
    /// Optional tail-extent safety guard.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guard: Option<MmaTailGuard>,
}

/// Blackwell Programmatic Dependent Launch (PDL) control operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PdlOp {
    /// `griddepcontrol.wait` (`ACQBULK`): required before reading any mutable activation/state buffer.
    Wait,
    /// `griddepcontrol.launch_dependents`: releases dependent grid launch.
    Trigger,
}

/// CTA/warp reduction operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockReduceOp {
    /// Floating-point sum.
    Sum,
    /// Floating-point maximum.
    Max,
    /// Floating-point minimum.
    Min,
}

/// Hardware thread/block coordinate builtins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockBuiltin {
    /// `blockIdx.x` / `tgid.x` / `gl_WorkGroupID.x` (`CtaUniform`).
    BlockIdxX,
    /// `blockIdx.y` / `tgid.y` / `gl_WorkGroupID.y` (`CtaUniform`).
    BlockIdxY,
    /// `blockIdx.z` / `tgid.z` / `gl_WorkGroupID.z` (`CtaUniform`).
    BlockIdxZ,
    /// `threadIdx.x` / `tid` / `gl_LocalInvocationID.x` (`LaneVarying`).
    ThreadIdxX,
    /// `threadIdx.y` (`LaneVarying`).
    ThreadIdxY,
    /// `threadIdx.z` (`LaneVarying`).
    ThreadIdxZ,
    /// `blockDim.x` / `tpg` / `gl_WorkGroupSize.x` (`CtaUniform`).
    BlockDimX,
    /// `gridDim.x` / `grid_size.x` / `gl_NumWorkGroups.x` (`CtaUniform`).
    GridDimX,
    /// `gridDim.y` / `grid_size.y` / `gl_NumWorkGroups.y` (`CtaUniform`).
    GridDimY,
    /// Warp / simdgroup / subgroup index within CTA (`WarpUniform`).
    WarpId,
    /// Lane index within warp / simdgroup / subgroup (`LaneVarying`).
    LaneId,
}

impl BlockBuiltin {
    /// Lattice uniformity of this hardware coordinate builtin.
    #[must_use]
    pub const fn uniformity(self) -> Uniformity {
        match self {
            Self::BlockIdxX
            | Self::BlockIdxY
            | Self::BlockIdxZ
            | Self::BlockDimX
            | Self::GridDimX
            | Self::GridDimY => Uniformity::CtaUniform,
            Self::WarpId => Uniformity::WarpUniform,
            Self::ThreadIdxX | Self::ThreadIdxY | Self::ThreadIdxZ | Self::LaneId => {
                Uniformity::LaneVarying
            }
        }
    }
}

/// Exact format conversion codec operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodecConvertOp {
    /// BF16 storage (`bf16` / `u16`) -> F32.
    Bf16ToF32,
    /// F32 -> BF16 storage (round-to-nearest-even).
    F32ToBf16,
    /// FP16 storage -> F32.
    F16ToF32,
    /// F32 -> FP16 storage.
    F32ToF16,
    /// FP8 E4M3 bits (`u8`) -> F32.
    E4m3ToF32,
    /// F32 -> FP8 E4M3 bits (`u8`, saturating to 448.0).
    F32ToE4m3,
    /// FP4 E2M1 4-bit nibble (`u8`/`u32`) -> F32 via exact LUT.
    E2m1NibbleToF32,
    /// F32 -> FP4 E2M1 4-bit nibble (`u8`).
    F32ToE2m1Nibble,
    /// UE8M0 exponent byte (`u8`) -> F32 power-of-two scale.
    Ue8m0ToF32,
    /// Bitwise reinterpret `f32` -> `u32`.
    F32BitsToU32,
    /// Bitwise reinterpret `u32` -> `f32`.
    U32BitsToF32,
    /// Order-preserving monotone `f32` -> `u32` key:
    /// `u = bits(x); u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u)`.
    F32ToOrderedU32,
}

/// Atomic read-modify-write operator for [`BlockStmt::AtomicRmw`] and [`LaneStmt::AtomicRmw`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AtomicOp {
    /// Atomic fetch-add (`old = *ptr; *ptr += value`).
    Add,
}

/// Unary scalar arithmetic / math operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockUnaryOp {
    /// Arithmetic negation (`-x`).
    Neg,
    /// Logical negation (`!x`).
    Not,
    /// Floating-point absolute value (`fabsf` / `fabs` / `abs`).
    Abs,
    /// Square root (`sqrtf` / `sqrt`).
    Sqrt,
    /// Reciprocal square root (`rsqrtf` / `rsqrt` / `inversesqrt`).
    Rsqrt,
    /// Natural exponential (`expf` / `exp`).
    Exp,
    /// Fast FMA-polynomial base-2 exponential (`2^x`, FlashAttention-4 SFU offload).
    FastExp2,
    /// Natural logarithm (`logf` / `log`).
    Log,
    /// Hyperbolic tangent (`tanhf` / `tanh`).
    Tanh,
    /// Logistic sigmoid (`1 / (1 + exp(-x))`).
    Sigmoid,
    /// SiLU / Swish (`x * sigmoid(x)`).
    Silu,
    /// Floor (`floorf` / `floor`).
    Floor,
    /// Ceiling (`ceilf` / `ceil`).
    Ceil,
    /// Round to nearest even (`rintf` / `rint` / `roundEven`).
    RoundEven,
    /// Sine (`sinf` / `sin`).
    Sin,
    /// Cosine (`cosf` / `cos`).
    Cos,
}

/// Binary scalar arithmetic, bitwise, comparison, and logical operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockBinaryOp {
    /// Addition (`+`).
    Add,
    /// Subtraction (`-`).
    Sub,
    /// Multiplication (`*`).
    Mul,
    /// Division (`/`).
    Div,
    /// Remainder (`%`).
    Rem,
    /// Bitwise AND (`&`).
    BitAnd,
    /// Bitwise OR (`|`).
    BitOr,
    /// Bitwise XOR (`^`).
    BitXor,
    /// Left shift (`<<`).
    Shl,
    /// Right shift (`>>`).
    Shr,
    /// Minimum (`min(a, b)`).
    Min,
    /// Maximum (`max(a, b)`).
    Max,
    /// Equality (`==`).
    Eq,
    /// Inequality (`!=`).
    Ne,
    /// Less-than (`<`).
    Lt,
    /// Less-than-or-equal (`<=`).
    Le,
    /// Greater-than (`>`).
    Gt,
    /// Greater-than-or-equal (`>=`).
    Ge,
    /// Logical AND (`&&`).
    And,
    /// Logical OR (`||`).
    Or,
    /// Floating-point exponentiation (`powf(a, b)` / `pow(a, b)`).
    Pow,
}

/// Loop induction variable update rule.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ForStep {
    /// Additive increment (`var += step`, loop continues while `var < end`).
    Add(BlockExpr),
    /// Right-shift halving (`var >>= shift`, loop continues while `var > end`), used for tree reductions.
    Shr(u32),
}

/// Pure or memory-reading value expression in `BlockIr`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockExpr {
    /// Signed integer literal with explicit scalar type.
    IntLit(i64, ScalarType),
    /// Unsigned integer literal with explicit scalar type.
    UIntLit(u64, ScalarType),
    /// Floating-point literal with explicit scalar type.
    FloatLit(f64, ScalarType),
    /// Boolean literal.
    BoolLit(bool),
    /// Reference to a local variable or ABI scalar parameter.
    Var(String),
    /// Hardware thread/block coordinate builtin.
    Builtin(BlockBuiltin),
    /// Scalar type conversion (numeric cast).
    Cast {
        /// Source expression.
        expr: Box<BlockExpr>,
        /// Target scalar type.
        to: ScalarType,
    },
    /// Exact low-precision codec conversion (BF16/FP16/FP8/FP4/UE8M0).
    CodecConvert {
        /// Conversion codec.
        op: CodecConvertOp,
        /// Input expression.
        expr: Box<BlockExpr>,
    },
    /// Unary arithmetic/math operation.
    Unary {
        /// Operator.
        op: BlockUnaryOp,
        /// Operand.
        expr: Box<BlockExpr>,
    },
    /// Binary arithmetic/bitwise/comparison/logical operation.
    Binary {
        /// Operator.
        op: BlockBinaryOp,
        /// Left operand.
        lhs: Box<BlockExpr>,
        /// Right operand.
        rhs: Box<BlockExpr>,
    },
    /// Fused multiply-add (`a * b + c`).
    Fma {
        /// Multiplicand A.
        a: Box<BlockExpr>,
        /// Multiplicand B.
        b: Box<BlockExpr>,
        /// Addend C.
        c: Box<BlockExpr>,
    },
    /// Branchless ternary select (`cond ? then_val : else_val`).
    Select {
        /// Boolean condition.
        cond: Box<BlockExpr>,
        /// Value when `cond` is true.
        then_val: Box<BlockExpr>,
        /// Value when `cond` is false.
        else_val: Box<BlockExpr>,
    },
    /// Scalar element load from `Global`, `Shared`, `Register` (local array), or `Constant`.
    Load {
        /// Address space.
        space: MemSpace,
        /// Buffer / shared alloc / local array name.
        buf: String,
        /// Element scalar type stored in `buf`.
        elem_ty: ScalarType,
        /// Element index expression.
        index: Box<BlockExpr>,
        /// Thread aliasing scope (used for `MemSpace::Shared` in Pass 4).
        scope: AccessScope,
        /// Alignment proof.
        align: AlignProof,
    },
    /// Vectorized load with explicit [`AlignProof`].
    VecLoad(Box<VecLoadStore>),
    /// Extracts a single scalar lane from a packed [`BlockType::Vector`] expression.
    VecExtract {
        /// Vector expression (typically a `Var` bound by `VecLoad`).
        vec: Box<BlockExpr>,
        /// Scalar element type of the vector.
        elem_ty: ScalarType,
        /// Static lane index (`0..lanes`).
        lane: u8,
    },
    /// Bounds-checked quantized block element read.
    QuantRead(Box<BlockQuantAccess>),
    /// Intra-warp XOR butterfly shuffle (`__shfl_xor_sync` / `simd_shuffle_xor` / `subgroupShuffleXor`).
    WarpShuffleXor {
        /// Value to exchange across lanes.
        value: Box<BlockExpr>,
        /// Lane XOR mask.
        mask: Box<BlockExpr>,
    },
    /// Intra-warp reduction (`warp_sum` / `simd_sum` / `subgroupAdd`).
    WarpReduce {
        /// Reduction operator.
        op: BlockReduceOp,
        /// Per-lane input value.
        value: Box<BlockExpr>,
    },
    /// Packed 4-way signed 8-bit integer dot-product accumulate:
    /// `acc + sum_{i=0..4} s8(a[i]) * s8(b[i])`.
    /// All three operands are `I32`/`U32` (4 packed `i8` lanes in `a` & `b`, `i32` in `acc`);
    /// returns `I32`.
    Dot4I8 {
        /// Packed 4xi8 operand A (`I32`/`U32`).
        a: Box<BlockExpr>,
        /// Packed 4xi8 operand B (`I32`/`U32`).
        b: Box<BlockExpr>,
        /// Accumulator (`I32`).
        acc: Box<BlockExpr>,
    },
}

/// Strictly lane-local statement allowed inside [`BlockStmt::LanePredicated`],
/// [`BlockStmt::LaneIf`], and [`BlockStmt::LaneFor`].
///
/// **Crucial safety property**: CTA-collective operations (`Sync`, `BlockReduce`, `AsyncCopy`,
/// `MmaTile`, `Pdl`, `UniformEarlyReturn`) are **absent** from this enum and therefore
/// syntactically unrepresentable in divergent lane control flow.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LaneStmt {
    /// Local register variable declaration.
    Let {
        /// Variable identifier.
        name: String,
        /// Value type.
        ty: BlockType,
        /// Initializer expression.
        expr: BlockExpr,
    },
    /// Thread-private fixed-size local array declaration (e.g. `float blk[16]`).
    LocalArray {
        /// Array identifier.
        name: String,
        /// Element scalar type.
        elem_ty: ScalarType,
        /// Static element count.
        len: usize,
    },
    /// Mutable variable assignment.
    Assign {
        /// Variable identifier.
        name: String,
        /// New value expression.
        expr: BlockExpr,
    },
    /// Scalar element store.
    Store {
        /// Address space.
        space: MemSpace,
        /// Buffer / shared alloc / local array name.
        buf: String,
        /// Element scalar type stored in `buf`.
        elem_ty: ScalarType,
        /// Element index expression.
        index: BlockExpr,
        /// Value expression to store.
        value: BlockExpr,
        /// Thread aliasing scope (used for `MemSpace::Shared` in Pass 4).
        scope: AccessScope,
        /// Alignment proof.
        align: AlignProof,
    },
    /// Vectorized store with explicit [`AlignProof`].
    VecStore(VecLoadStore),
    /// Atomic read-modify-write on `MemSpace::Shared` or `MemSpace::Global` (`U32` or `F32`).
    /// If `dst` is `Some(var)`, assigns the pre-operation old value to existing local `var`.
    AtomicRmw {
        /// Optional existing local variable receiving the pre-operation value.
        dst: Option<String>,
        /// Target address space (`MemSpace::Shared` or `MemSpace::Global`).
        space: MemSpace,
        /// Target shared allocation or global buffer name.
        buf: String,
        /// Element scalar type (`ScalarType::U32` or `ScalarType::F32`).
        elem_ty: ScalarType,
        /// Element index expression.
        index: BlockExpr,
        /// Operand value expression.
        value: BlockExpr,
        /// Atomic operation kind.
        op: AtomicOp,
    },
    /// Lane-divergent conditional (strictly contains [`LaneStmt`]).
    If {
        /// Boolean condition (may be `LaneVarying`).
        cond: BlockExpr,
        /// Then-branch statements.
        then_body: Vec<LaneStmt>,
        /// Else-branch statements.
        else_body: Vec<LaneStmt>,
    },
    /// Lane-divergent loop (strictly contains [`LaneStmt`]).
    For {
        /// Induction variable name.
        var: String,
        /// Induction variable scalar type.
        ty: ScalarType,
        /// Initial value.
        start: BlockExpr,
        /// Loop bound.
        end: BlockExpr,
        /// Step rule.
        step: ForStep,
        /// Optional unroll hint.
        unroll: Option<u32>,
        /// Loop body statements.
        body: Vec<LaneStmt>,
    },
    /// Compile-time branch inside a lane region eliminated by Pass 0 (`specialize_block_kernel`).
    ComptimeIf {
        /// Compile-time boolean condition expression.
        cond: BlockExpr,
        /// Statements kept when `cond` evaluates to `true`.
        then_body: Vec<LaneStmt>,
        /// Statements kept when `cond` evaluates to `false`.
        else_body: Vec<LaneStmt>,
    },
    /// Compile-time statically unrolled loop inside a lane region eliminated by Pass 0.
    ComptimeFor {
        /// Induction variable substituted with `UIntLit(i, U32)` in each unrolled iteration.
        var: String,
        /// Inclusive start bound.
        start: BlockExpr,
        /// Exclusive end bound.
        end: BlockExpr,
        /// Statements unrolled `end - start` times.
        body: Vec<LaneStmt>,
    },
    /// Diagnostic comment emitted into backend output.
    Comment(String),
}

/// Top-level / CTA-uniform statement in a [`BlockKernel`].
///
/// Collective synchronization and matrix operations exist ONLY here (never in [`LaneStmt`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockStmt {
    /// Local register variable declaration.
    Let {
        /// Variable identifier.
        name: String,
        /// Value type.
        ty: BlockType,
        /// Initializer expression.
        expr: BlockExpr,
    },
    /// Thread-private fixed-size local array declaration.
    LocalArray {
        /// Array identifier.
        name: String,
        /// Element scalar type.
        elem_ty: ScalarType,
        /// Static element count.
        len: usize,
    },
    /// Mutable variable assignment.
    Assign {
        /// Variable identifier.
        name: String,
        /// New value expression.
        expr: BlockExpr,
    },
    /// Scalar element store.
    Store {
        /// Address space.
        space: MemSpace,
        /// Buffer / shared alloc / local array name.
        buf: String,
        /// Element scalar type stored in `buf`.
        elem_ty: ScalarType,
        /// Element index expression.
        index: BlockExpr,
        /// Value expression to store.
        value: BlockExpr,
        /// Thread aliasing scope (used for `MemSpace::Shared` in Pass 4).
        scope: AccessScope,
        /// Alignment proof.
        align: AlignProof,
    },
    /// Vectorized store with explicit [`AlignProof`].
    VecStore(VecLoadStore),
    /// Atomic read-modify-write on `MemSpace::Shared` or `MemSpace::Global` (`U32` or `F32`).
    /// If `dst` is `Some(var)`, assigns the pre-operation old value to existing local `var`.
    AtomicRmw {
        /// Optional existing local variable receiving the pre-operation value.
        dst: Option<String>,
        /// Target address space (`MemSpace::Shared` or `MemSpace::Global`).
        space: MemSpace,
        /// Target shared allocation or global buffer name.
        buf: String,
        /// Element scalar type (`ScalarType::U32` or `ScalarType::F32`).
        elem_ty: ScalarType,
        /// Element index expression.
        index: BlockExpr,
        /// Operand value expression.
        value: BlockExpr,
        /// Atomic operation kind.
        op: AtomicOp,
    },
    /// CTA-uniform conditional (Pass 1 enforces `cond` is [`Uniformity::CtaUniform`]).
    UniformIf {
        /// CTA-uniform boolean condition.
        cond: BlockExpr,
        /// Then-branch statements (may contain barriers/collectives).
        then_body: Vec<BlockStmt>,
        /// Else-branch statements (may contain barriers/collectives).
        else_body: Vec<BlockStmt>,
    },
    /// CTA-uniform loop (Pass 1 enforces `start`, `end`, `step` are [`Uniformity::CtaUniform`]).
    UniformFor {
        /// Induction variable name.
        var: String,
        /// Induction variable scalar type.
        ty: ScalarType,
        /// Initial value (must be `CtaUniform`).
        start: BlockExpr,
        /// Loop bound (must be `CtaUniform`).
        end: BlockExpr,
        /// Step rule (must be `CtaUniform`).
        step: ForStep,
        /// Optional unroll hint.
        unroll: Option<u32>,
        /// Loop body statements (may contain barriers/collectives).
        body: Vec<BlockStmt>,
    },
    /// CTA-uniform early exit (`if (cond) return;`; Pass 1 rejects lane-varying `cond`).
    UniformEarlyReturn {
        /// CTA-uniform exit condition.
        cond: BlockExpr,
    },
    /// Lane-predicated region (`if (cond) { ... }`) whose body is strictly `Vec<LaneStmt>`.
    LanePredicated {
        /// Per-lane boolean condition.
        cond: BlockExpr,
        /// Strictly lane-local statements (zero barriers representable).
        body: Vec<LaneStmt>,
    },
    /// Lane-divergent if/else whose arms are strictly `Vec<LaneStmt>`.
    LaneIf {
        /// Per-lane boolean condition.
        cond: BlockExpr,
        /// Strictly lane-local then statements.
        then_body: Vec<LaneStmt>,
        /// Strictly lane-local else statements.
        else_body: Vec<LaneStmt>,
    },
    /// Lane-divergent loop whose body is strictly `Vec<LaneStmt>`.
    LaneFor {
        /// Induction variable name.
        var: String,
        /// Induction variable scalar type.
        ty: ScalarType,
        /// Initial value (may depend on `ThreadIdx`).
        start: BlockExpr,
        /// Loop bound.
        end: BlockExpr,
        /// Step rule.
        step: ForStep,
        /// Optional unroll hint.
        unroll: Option<u32>,
        /// Strictly lane-local body statements.
        body: Vec<LaneStmt>,
    },
    /// Structured barrier/fence with Pass-2-synthesized backend flags.
    Sync(SyncOp),
    /// CTA-wide floating-point block reduction storing the CTA-uniform result in `dst`.
    ///
    /// Uses `scratch` (a declared [`SharedAlloc`]). Pass 2 sets `trailing_barrier = true`
    /// whenever `scratch` is reused across a loop back-edge or multiple reductions.
    BlockReduce {
        /// Destination local variable name (receives `CtaUniform` `F32` result).
        dst: String,
        /// Reduction operator (`Sum`, `Max`, `Min`).
        op: BlockReduceOp,
        /// Per-lane input `F32` expression.
        value: BlockExpr,
        /// Name of the declared `F32` [`SharedAlloc`] scratch buffer.
        scratch: String,
        /// Number of participating threads in the CTA (typically `launch.block_dim[0]`).
        width: u32,
        /// When `true`, emits a trailing CTA barrier after broadcasting `scratch[0]` so
        /// subsequent reuse of `scratch` cannot create a WAR race.
        trailing_barrier: bool,
    },
    /// Asynchronous global->shared copy primitive (`cp.async`).
    AsyncCopy(AsyncCopyOp),
    /// Tensor-core / cooperative-matrix / Metal 4 `matmul2d` tile multiply-accumulate.
    MmaTile(MmaTileOp),
    /// Cooperative CTA 2D tile copy between `Global` and `Shared` with optional XOR swizzle
    /// and bounds-guarded zero-fill.
    CopyTile(CopyTileOp),
    /// Declares and zero-initializes a register-resident cooperative [`BlockType::TileFragment`]
    /// accumulator live across K-loop iterations.
    FragZero {
        /// Accumulator fragment variable name.
        name: String,
        /// Tile M dimension (rows).
        rows: u8,
        /// Tile N dimension (cols).
        cols: u8,
        /// Accumulator element scalar type (typically `ScalarType::F32`).
        elem_ty: ScalarType,
    },
    /// Persistent-accumulator tile MMA (`acc += A_tile * B_tile^T` or `A_tile * B_tile`)
    /// keeping `acc` register-resident across K-loop iterations.
    MmaAccum(MmaAccumOp),
    /// Stores a register-resident [`BlockType::TileFragment`] out to `Global` or `Shared`.
    FragStore(FragStoreOp),
    /// Blackwell Programmatic Dependent Launch (`Wait` / `Trigger`).
    Pdl(PdlOp),
    /// Compile-time branch eliminated by Pass 0 (`specialize_block_kernel`) before Pass 1–4.
    ComptimeIf {
        /// Compile-time boolean condition expression.
        cond: BlockExpr,
        /// Statements kept when `cond` evaluates to `true`.
        then_body: Vec<BlockStmt>,
        /// Statements kept when `cond` evaluates to `false`.
        else_body: Vec<BlockStmt>,
    },
    /// Compile-time statically unrolled loop eliminated by Pass 0 before Pass 1–4.
    ComptimeFor {
        /// Induction variable substituted with `UIntLit(i, U32)` in each unrolled iteration.
        var: String,
        /// Inclusive start bound.
        start: BlockExpr,
        /// Exclusive end bound.
        end: BlockExpr,
        /// Statements unrolled `end - start` times.
        body: Vec<BlockStmt>,
    },
    /// Diagnostic comment emitted into backend output.
    Comment(String),
}

/// Launch configuration metadata for a [`BlockKernel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchGeometry {
    /// CTA / threadgroup / workgroup dimensions `[x, y, z]`.
    pub block_dim: [u32; 3],
    /// Default grid dimensions `[x, y, z]`.
    pub default_grid: [u32; 3],
    /// Minimum blocks per SM hint for CUDA `__launch_bounds__` (`0` = omit).
    pub min_blocks_per_sm: u32,
    /// Thread-block cluster size (`0` or `1` = no cluster).
    pub cluster_size: u32,
}

impl Default for LaunchGeometry {
    fn default() -> Self {
        Self {
            block_dim: [256, 1, 1],
            default_grid: [1, 1, 1],
            min_blocks_per_sm: 2,
            cluster_size: 0,
        }
    }
}

/// Complete typed mid-level kernel representation in Laminar's `BlockIr`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlockKernel {
    /// Entry-point kernel symbol name.
    pub name: String,
    /// Strongly-typed host/device parameter ABI.
    pub abi: KernelAbi,
    /// Buffer parameter names proven immutable / read-only for Blackwell PDL pre-`ACQBULK` loads.
    pub pdl_readonly_buffers: BTreeSet<String>,
    /// Launch geometry and occupancy hints.
    pub launch: LaunchGeometry,
    /// Blackwell Programmatic Dependent Launch policy.
    pub pdl: PdlPolicy,
    /// Declared CTA shared-memory allocations (verified for capacity & races by Pass 4).
    pub shared_allocs: Vec<SharedAlloc>,
    /// Ordered top-level CTA-uniform statement body.
    pub body: Vec<BlockStmt>,
    /// Explicit `grid (x, y, z)` launch expressions, which may reference scalar ABI
    /// parameters. The schedule's [default grid](LaunchGeometry::default_grid)
    /// remains available for launches without an explicit grid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_exprs: Option<Box<[crate::lang::DimExpr; 3]>>,
    /// Optional original `.lam` `map` / `reduce_rows` sugar retained strictly for lossless
    /// `laminar fmt --check` round-tripping, schedule-aware re-lowering during autotuning,
    /// and native multi-threaded C++20 SIMD CPU emission (`laminar-vision`).
    ///
    /// All GPU/JIT/oracle backends execute `body` directly as standard `BlockIr`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scalar_source: Option<Box<crate::dsl::scalar_ir::ScalarKernelSpec>>,
}

impl BlockKernel {
    /// Returns the original `.lam` `map` / `reduce_rows` sugar if this `BlockKernel` was
    /// desugared from scalar syntax in the frontend.
    #[must_use]
    pub fn scalar_source(&self) -> Option<&crate::dsl::scalar_ir::ScalarKernelSpec> {
        self.scalar_source.as_deref()
    }
    /// Total CTA shared-memory footprint in bytes across all declared [`SharedAlloc`]s
    /// (max end offset across all allocations).
    #[must_use]
    pub fn total_shared_bytes(&self) -> usize {
        self.shared_allocs
            .iter()
            .map(|a| a.offset_bytes.saturating_add(a.size_bytes()))
            .max()
            .unwrap_or(0)
    }

    /// Looks up a declared [`SharedAlloc`] by symbol name.
    #[must_use]
    pub fn shared_alloc(&self, name: &str) -> Option<&SharedAlloc> {
        self.shared_allocs.iter().find(|a| a.name == name)
    }

    /// Populates `pdl_readonly_buffers` from `abi` using [`crate::dsl::ArgRole::allows_cuda_restrict`].
    pub fn populate_pdl_readonly_from_abi(&mut self) {
        self.pdl_readonly_buffers.clear();
        for buf in self.abi.buffers() {
            if buf.read_only && buf.role.allows_cuda_restrict(true) {
                self.pdl_readonly_buffers.insert(buf.name.clone());
            }
        }
    }
}

// ============================================================================
// Ergonomic Expression & Statement Builders
// ============================================================================

/// Shorthand builders for constructing [`BlockExpr`] trees cleanly.
impl BlockExpr {
    /// `Var(name)`
    #[must_use]
    pub fn var(name: impl Into<String>) -> Self {
        Self::Var(name.into())
    }

    /// `UIntLit(v, ScalarType::U32)`
    #[must_use]
    pub const fn u32_lit(v: u32) -> Self {
        Self::UIntLit(v as u64, ScalarType::U32)
    }

    /// `IntLit(v, ScalarType::I32)`
    #[must_use]
    pub const fn i32_lit(v: i32) -> Self {
        Self::IntLit(v as i64, ScalarType::I32)
    }

    /// `UIntLit(v, ScalarType::U64)`
    #[must_use]
    pub const fn u64_lit(v: u64) -> Self {
        Self::UIntLit(v, ScalarType::U64)
    }

    /// `FloatLit(v, ScalarType::F32)`
    #[must_use]
    pub fn f32_lit(v: f32) -> Self {
        Self::FloatLit(f64::from(v), ScalarType::F32)
    }

    /// `FloatLit(v, ScalarType::F16)`
    #[must_use]
    pub const fn f16_lit(v: f64) -> Self {
        Self::FloatLit(v, ScalarType::F16)
    }

    /// `Cast { expr, to }`
    #[must_use]
    pub fn cast(self, to: ScalarType) -> Self {
        Self::Cast {
            expr: Box::new(self),
            to,
        }
    }

    /// `CodecConvert { op, expr }`
    #[must_use]
    pub fn codec(self, op: CodecConvertOp) -> Self {
        Self::CodecConvert {
            op,
            expr: Box::new(self),
        }
    }

    /// `Unary { op, expr }`
    #[must_use]
    pub fn unary(self, op: BlockUnaryOp) -> Self {
        Self::Unary {
            op,
            expr: Box::new(self),
        }
    }

    /// `Binary { op, lhs, rhs }`
    #[must_use]
    pub fn bin(self, op: BlockBinaryOp, rhs: Self) -> Self {
        Self::Binary {
            op,
            lhs: Box::new(self),
            rhs: Box::new(rhs),
        }
    }

    /// `Fma { a, b, c }` (`a * b + c`)
    #[must_use]
    pub fn fma(a: Self, b: Self, c: Self) -> Self {
        Self::Fma {
            a: Box::new(a),
            b: Box::new(b),
            c: Box::new(c),
        }
    }

    /// `Select { cond, then_val, else_val }`
    #[must_use]
    pub fn select(cond: Self, then_val: Self, else_val: Self) -> Self {
        Self::Select {
            cond: Box::new(cond),
            then_val: Box::new(then_val),
            else_val: Box::new(else_val),
        }
    }

    /// Global buffer scalar load.
    #[must_use]
    pub fn load_global(buf: impl Into<String>, elem_ty: ScalarType, index: Self) -> Self {
        Self::Load {
            space: MemSpace::Global,
            buf: buf.into(),
            elem_ty,
            index: Box::new(index),
            scope: AccessScope::CrossWarp,
            align: AlignProof::Unaligned,
        }
    }

    /// Shared-memory scalar load with explicit aliasing scope.
    #[must_use]
    pub fn load_shared(
        buf: impl Into<String>,
        elem_ty: ScalarType,
        index: Self,
        scope: AccessScope,
    ) -> Self {
        Self::Load {
            space: MemSpace::Shared,
            buf: buf.into(),
            elem_ty,
            index: Box::new(index),
            scope,
            align: AlignProof::Unaligned,
        }
    }

    /// Thread-private register array load.
    #[must_use]
    pub fn load_local(buf: impl Into<String>, elem_ty: ScalarType, index: Self) -> Self {
        Self::Load {
            space: MemSpace::Register,
            buf: buf.into(),
            elem_ty,
            index: Box::new(index),
            scope: AccessScope::DisjointPerLane,
            align: AlignProof::Unaligned,
        }
    }

    /// Extracts static lane `lane` from a packed vector expression.
    #[must_use]
    pub fn vec_extract(self, elem_ty: ScalarType, lane: u8) -> Self {
        Self::VecExtract {
            vec: Box::new(self),
            elem_ty,
            lane,
        }
    }
}

/// Borrowed view of the 7 non-recursive statement variants shared identically by
/// [`BlockStmt`] and [`LaneStmt`], eliminating duplicate code across all backend emitters,
/// printers, and interpreters.
#[derive(Clone, Copy)]
pub(crate) enum CommonLeafStmtRef<'a> {
    Let {
        name: &'a str,
        ty: BlockType,
        expr: &'a BlockExpr,
    },
    LocalArray {
        name: &'a str,
        elem_ty: ScalarType,
        len: usize,
    },
    Assign {
        name: &'a str,
        expr: &'a BlockExpr,
    },
    Store {
        space: MemSpace,
        buf: &'a str,
        elem_ty: ScalarType,
        index: &'a BlockExpr,
        value: &'a BlockExpr,
        scope: AccessScope,
        align: &'a AlignProof,
    },
    VecStore(&'a VecLoadStore),
    AtomicRmw {
        dst: Option<&'a str>,
        space: MemSpace,
        buf: &'a str,
        elem_ty: ScalarType,
        index: &'a BlockExpr,
        value: &'a BlockExpr,
        op: AtomicOp,
    },
    Comment(&'a str),
}

impl BlockStmt {
    /// Projects leaf variants shared with [`LaneStmt`] into [`CommonLeafStmtRef`].
    #[must_use]
    pub(crate) fn as_common_leaf(&self) -> Option<CommonLeafStmtRef<'_>> {
        match self {
            Self::Let { name, ty, expr } => Some(CommonLeafStmtRef::Let {
                name,
                ty: *ty,
                expr,
            }),
            Self::LocalArray { name, elem_ty, len } => Some(CommonLeafStmtRef::LocalArray {
                name,
                elem_ty: *elem_ty,
                len: *len,
            }),
            Self::Assign { name, expr } => Some(CommonLeafStmtRef::Assign { name, expr }),
            Self::Store {
                space,
                buf,
                elem_ty,
                index,
                value,
                scope,
                align,
            } => Some(CommonLeafStmtRef::Store {
                space: *space,
                buf,
                elem_ty: *elem_ty,
                index,
                value,
                scope: *scope,
                align,
            }),
            Self::VecStore(vs) => Some(CommonLeafStmtRef::VecStore(vs)),
            Self::AtomicRmw {
                dst,
                space,
                buf,
                elem_ty,
                index,
                value,
                op,
            } => Some(CommonLeafStmtRef::AtomicRmw {
                dst: dst.as_deref(),
                space: *space,
                buf,
                elem_ty: *elem_ty,
                index,
                value,
                op: *op,
            }),
            Self::Comment(c) => Some(CommonLeafStmtRef::Comment(c)),
            _ => None,
        }
    }
}

impl LaneStmt {
    /// Projects leaf variants shared with [`BlockStmt`] into [`CommonLeafStmtRef`].
    #[must_use]
    pub(crate) fn as_common_leaf(&self) -> Option<CommonLeafStmtRef<'_>> {
        match self {
            Self::Let { name, ty, expr } => Some(CommonLeafStmtRef::Let {
                name,
                ty: *ty,
                expr,
            }),
            Self::LocalArray { name, elem_ty, len } => Some(CommonLeafStmtRef::LocalArray {
                name,
                elem_ty: *elem_ty,
                len: *len,
            }),
            Self::Assign { name, expr } => Some(CommonLeafStmtRef::Assign { name, expr }),
            Self::Store {
                space,
                buf,
                elem_ty,
                index,
                value,
                scope,
                align,
            } => Some(CommonLeafStmtRef::Store {
                space: *space,
                buf,
                elem_ty: *elem_ty,
                index,
                value,
                scope: *scope,
                align,
            }),
            Self::VecStore(vs) => Some(CommonLeafStmtRef::VecStore(vs)),
            Self::AtomicRmw {
                dst,
                space,
                buf,
                elem_ty,
                index,
                value,
                op,
            } => Some(CommonLeafStmtRef::AtomicRmw {
                dst: dst.as_deref(),
                space: *space,
                buf,
                elem_ty: *elem_ty,
                index,
                value,
                op: *op,
            }),
            Self::Comment(c) => Some(CommonLeafStmtRef::Comment(c)),
            _ => None,
        }
    }
}
