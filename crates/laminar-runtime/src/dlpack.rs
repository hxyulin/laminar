//! Zero-copy DLPack (v0.8 / v1.0 C-ABI) tensor exchange structures.
//!
//! Directly binary-compatible with PyTorch (`torch.from_dlpack` / `torch.to_dlpack`),
//! NumPy (`np.from_dlpack`), and JAX (`jax.dlpack.from_dlpack`).

use std::ffi::c_void;

use anyhow::{bail, ensure};
use laminar_core::graph::DType;

/// Standard DLPack `DLDeviceType` constants.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DLDeviceType {
    /// Host CPU memory (`kDLCPU = 1`).
    Cpu = 1,
    /// NVIDIA CUDA device memory (`kDLCUDA = 2`).
    Cuda = 2,
    /// Page-locked CUDA host memory (`kDLCUDAHost = 3`).
    CudaHost = 3,
    /// Vulkan device memory (`kDLVulkan = 7`).
    Vulkan = 7,
    /// Apple Metal unified/device memory (`kDLMetal = 8`).
    Metal = 8,
}

/// Standard DLPack `DLDevice`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDevice {
    /// Device kind (`DLDeviceType` discriminant).
    pub device_type: i32,
    /// Zero-based device ordinal.
    pub device_id: i32,
}

/// Standard DLPack `DLDataType` (`code`: 0=int, 1=uint, 2=float, 4=bfloat).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDataType {
    /// Type code (`0` = int, `1` = uint, `2` = IEEE float, `4` = bfloat16).
    pub code: u8,
    /// Element bit width (`8`, `16`, `32`, `64`).
    pub bits: u8,
    /// Vector lanes (almost always `1`).
    pub lanes: u16,
}

impl DLDataType {
    /// Converts a Laminar [`DType`] to a standard [`DLDataType`].
    pub fn from_laminar(dt: DType) -> anyhow::Result<Self> {
        match dt {
            DType::F32 => Ok(Self {
                code: 2,
                bits: 32,
                lanes: 1,
            }),
            DType::F16 => Ok(Self {
                code: 2,
                bits: 16,
                lanes: 1,
            }),
            DType::Bf16 => Ok(Self {
                code: 4,
                bits: 16,
                lanes: 1,
            }),
            DType::I32 => Ok(Self {
                code: 0,
                bits: 32,
                lanes: 1,
            }),
            DType::U32 => Ok(Self {
                code: 1,
                bits: 32,
                lanes: 1,
            }),
            DType::F64 => Ok(Self {
                code: 2,
                bits: 64,
                lanes: 1,
            }),
            DType::U16 => Ok(Self {
                code: 1,
                bits: 16,
                lanes: 1,
            }),
            DType::I64 => Ok(Self {
                code: 0,
                bits: 64,
                lanes: 1,
            }),
            DType::U64 => Ok(Self {
                code: 1,
                bits: 64,
                lanes: 1,
            }),
            DType::U8 | DType::Fp8E4m3 => Ok(Self {
                code: 1,
                bits: 8,
                lanes: 1,
            }),
            DType::Int8 => Ok(Self {
                code: 0,
                bits: 8,
                lanes: 1,
            }),
            other => bail!("DType {other} has no standard DLPack element code"),
        }
    }

    /// Converts a [`DLDataType`] back into a Laminar [`DType`].
    pub fn to_laminar(self) -> anyhow::Result<DType> {
        match (self.code, self.bits, self.lanes) {
            (2, 64, 1) => Ok(DType::F64),
            (2, 32, 1) => Ok(DType::F32),
            (2, 16, 1) => Ok(DType::F16),
            (4, 16, 1) => Ok(DType::Bf16),
            (1, 16, 1) => Ok(DType::U16),
            (0, 32, 1) => Ok(DType::I32),
            (1, 32, 1) => Ok(DType::U32),
            (0, 64, 1) => Ok(DType::I64),
            (1, 64, 1) => Ok(DType::U64),
            (1, 8, 1) => Ok(DType::Fp8E4m3),
            (0, 8, 1) => Ok(DType::Int8),
            other => bail!("unsupported DLDataType {other:?}"),
        }
    }
}

/// Standard DLPack `DLTensor`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DLTensor {
    /// Raw data pointer (host or device address).
    pub data: *mut c_void,
    /// Target device.
    pub device: DLDevice,
    /// Number of dimensions.
    pub ndim: i32,
    /// Element data type.
    pub dtype: DLDataType,
    /// Pointer to `ndim` shape extents.
    pub shape: *mut i64,
    /// Optional pointer to `ndim` element strides (null means compact row-major).
    pub strides: *mut i64,
    /// Byte offset added to `data`.
    pub byte_offset: u64,
}

/// Standard DLPack `DLManagedTensor`.
#[repr(C)]
pub struct DLManagedTensor {
    /// Tensor view metadata.
    pub dl_tensor: DLTensor,
    /// Opaque owner context passed to `deleter`.
    pub manager_ctx: *mut c_void,
    /// Optional finalizer called by the consumer when dropping the tensor.
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

struct OwnedCpuDlPackCtx {
    data: Vec<u8>,
    shape: Vec<i64>,
}

unsafe extern "C" fn drop_owned_cpu_dlpack(managed: *mut DLManagedTensor) {
    if managed.is_null() {
        return;
    }
    // SAFETY: `managed` and `manager_ctx` were allocated by `Box::into_raw` in `into_dlpack_cpu`.
    unsafe {
        let boxed = Box::from_raw(managed);
        if !boxed.manager_ctx.is_null() {
            let _ctx = Box::from_raw(boxed.manager_ctx.cast::<OwnedCpuDlPackCtx>());
        }
    }
}

/// Wraps an owned CPU byte buffer as a heap-allocated `DLManagedTensor` ready for zero-copy
/// handoff to PyTorch/NumPy/JAX.
pub fn into_dlpack_cpu(
    data: Vec<u8>,
    shape: &[usize],
    dtype: DType,
) -> anyhow::Result<*mut DLManagedTensor> {
    let dl_dtype = DLDataType::from_laminar(dtype)?;
    let expected_bytes = dtype.bytes_for(shape.iter().product::<usize>().max(1));
    ensure!(
        data.len() >= expected_bytes,
        "buffer too small for DLPack tensor: {} < {expected_bytes}",
        data.len()
    );
    let shape_i64: Vec<i64> = shape
        .iter()
        .map(|&d| i64::try_from(d).expect("shape dim fits i64"))
        .collect();
    let mut ctx = Box::new(OwnedCpuDlPackCtx {
        data,
        shape: shape_i64,
    });
    let data_ptr = ctx.data.as_mut_ptr().cast::<c_void>();
    let shape_ptr = ctx.shape.as_mut_ptr();
    let ndim = i32::try_from(ctx.shape.len())?;
    let managed = Box::new(DLManagedTensor {
        dl_tensor: DLTensor {
            data: data_ptr,
            device: DLDevice {
                device_type: DLDeviceType::Cpu as i32,
                device_id: 0,
            },
            ndim,
            dtype: dl_dtype,
            shape: shape_ptr,
            strides: std::ptr::null_mut(),
            byte_offset: 0,
        },
        manager_ctx: Box::into_raw(ctx).cast::<c_void>(),
        deleter: Some(drop_owned_cpu_dlpack),
    });
    Ok(Box::into_raw(managed))
}

/// Reads shape, dtype, and copied host bytes from a CPU `DLManagedTensor` and invokes its deleter.
///
/// # Safety
/// `managed` must be a valid pointer to a live `DLManagedTensor` with CPU-accessible memory.
pub unsafe fn consume_dlpack_cpu(
    managed: *mut DLManagedTensor,
) -> anyhow::Result<(Vec<u8>, Vec<usize>, DType)> {
    ensure!(!managed.is_null(), "null DLManagedTensor pointer");
    // SAFETY: Caller guarantees `managed` is valid and non-null.
    let t = unsafe { &(*managed).dl_tensor };
    ensure!(
        t.device.device_type == DLDeviceType::Cpu as i32
            || t.device.device_type == DLDeviceType::CudaHost as i32,
        "expected CPU DLPack tensor, got device_type={}",
        t.device.device_type
    );
    let dtype = t.dtype.to_laminar()?;
    let ndim = usize::try_from(t.ndim)?;
    // SAFETY: `t.shape` points to `ndim` valid `i64` extents.
    let shape_slice = unsafe { std::slice::from_raw_parts(t.shape, ndim) };
    let mut shape = Vec::with_capacity(ndim);
    let mut numel = 1usize;
    for &d in shape_slice {
        let du = usize::try_from(d)?;
        numel = numel.saturating_mul(du);
        shape.push(du);
    }
    let byte_len = dtype.bytes_for(numel);
    let offset = usize::try_from(t.byte_offset)?;
    // SAFETY: `t.data` + `byte_offset` points to at least `byte_len` readable host bytes.
    let slice = unsafe { std::slice::from_raw_parts(t.data.cast::<u8>().add(offset), byte_len) };
    let bytes = slice.to_vec();
    // SAFETY: Invoke DLPack consumer deleter if provided.
    unsafe {
        if let Some(del) = (*managed).deleter {
            del(managed);
        }
    }
    Ok((bytes, shape, dtype))
}
