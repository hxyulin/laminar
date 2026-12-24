//! Live Intel Level Zero (`libze_loader.so.1`) compute runtime via zero-dependency dynamic
//! loading (`DynLib`), unified zero-copy USM host/shared memory (`zeMemAllocHost` /
//! `zeMemAllocShared`), immediate command lists (`zeCommandListCreateImmediate`), pre-recorded
//! reusable command lists (`LevelZeroGraph`), SPIR-V module loading (`ZE_MODULE_FORMAT_IL_SPIRV`),
//! OpenCL-C 2.0 → SPIR-V compilation + `KernelCache`, and GPU global timestamps.
//!
//! Designed for Intel Iris Xe integrated GPUs (e.g., NUC i7-1360P Gen12 Xe-LP) and degrades
//! cleanly (`LevelZeroRuntime::is_available() == false`) on hosts without `libze_loader.so.1`
//! (such as macOS Apple Silicon).

use std::{
    ffi::{CStr, CString, c_char, c_void},
    fs,
    path::PathBuf,
    process::Command,
    ptr, slice,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use anyhow::{Context as _, bail, ensure};
use serde::{Deserialize, Serialize};

use laminar_runtime::{cache::KernelCache, dynlib::DynLib};

// ============================================================================
// Raw Level Zero 1.x C ABI Types & Constants (64-bit LP64, v1.16.1 verified)
// ============================================================================

type ZeResult = u32;
type ZeStructureType = u32;
type ZeFlags = u32;

type ZeDriverHandle = *mut c_void;
type ZeDeviceHandle = *mut c_void;
type ZeContextHandle = *mut c_void;
type ZeCommandQueueHandle = *mut c_void;
type ZeCommandListHandle = *mut c_void;
type ZeModuleHandle = *mut c_void;
type ZeModuleBuildLogHandle = *mut c_void;
type ZeKernelHandle = *mut c_void;
type ZeEventHandle = *mut c_void;
type ZeFenceHandle = *mut c_void;

const ZE_RESULT_SUCCESS: ZeResult = 0;

const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES: ZeStructureType = 0x03;
const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES: ZeStructureType = 0x06;
const ZE_STRUCTURE_TYPE_DEVICE_EXTERNAL_MEMORY_PROPERTIES: ZeStructureType = 0x0c;
const ZE_STRUCTURE_TYPE_CONTEXT_DESC: ZeStructureType = 0x0d;
const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC: ZeStructureType = 0x0e;
const ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC: ZeStructureType = 0x0f;
const ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC: ZeStructureType = 0x15;
const ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC: ZeStructureType = 0x16;
#[cfg_attr(
    not(target_os = "linux"),
    expect(dead_code, reason = "Linux DMA-BUF Level Zero FFI item")
)]
const ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES: ZeStructureType = 0x17;
#[cfg_attr(
    not(target_os = "linux"),
    expect(dead_code, reason = "Linux DMA-BUF Level Zero FFI item")
)]
const ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC: ZeStructureType = 0x18;
#[cfg_attr(
    not(target_os = "linux"),
    expect(dead_code, reason = "Linux DMA-BUF Level Zero FFI item")
)]
const ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD: ZeStructureType = 0x19;
#[cfg_attr(
    not(target_os = "linux"),
    expect(dead_code, reason = "Linux DMA-BUF Level Zero FFI item")
)]
const ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD: ZeStructureType = 0x1a;
const ZE_STRUCTURE_TYPE_MODULE_DESC: ZeStructureType = 0x1b;
const ZE_STRUCTURE_TYPE_KERNEL_DESC: ZeStructureType = 0x1d;

const ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF: ZeFlags = 1 << 1;

const ZE_DEVICE_TYPE_GPU: u32 = 1;
const ZE_DEVICE_PROPERTY_FLAG_INTEGRATED: ZeFlags = 1 << 0;
const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE: ZeFlags = 1 << 0;
const ZE_COMMAND_QUEUE_MODE_DEFAULT: u32 = 0;
const ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS: u32 = 1;
const ZE_COMMAND_QUEUE_PRIORITY_NORMAL: u32 = 0;
const ZE_MODULE_FORMAT_IL_SPIRV: u32 = 0;

const INTEL_VENDOR_ID: u32 = 0x8086;

#[repr(C)]
struct ZeDeviceProperties {
    stype: ZeStructureType,
    p_next: *mut c_void,
    device_type: u32,
    vendor_id: u32,
    device_id: u32,
    flags: ZeFlags,
    subdevice_id: u32,
    core_clock_rate: u32,
    max_mem_alloc_size: u64,
    max_hardware_contexts: u32,
    max_command_queue_priority: u32,
    num_threads_per_eu: u32,
    physical_eu_simd_width: u32,
    num_eus_per_subslice: u32,
    num_subslices_per_slice: u32,
    num_slices: u32,
    timer_resolution: u64,
    timestamp_valid_bits: u32,
    kernel_timestamp_valid_bits: u32,
    uuid: [u8; 16],
    name: [c_char; 256],
}

impl Default for ZeDeviceProperties {
    fn default() -> Self {
        Self {
            stype: ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES,
            p_next: ptr::null_mut(),
            device_type: 0,
            vendor_id: 0,
            device_id: 0,
            flags: 0,
            subdevice_id: 0,
            core_clock_rate: 0,
            max_mem_alloc_size: 0,
            max_hardware_contexts: 0,
            max_command_queue_priority: 0,
            num_threads_per_eu: 0,
            physical_eu_simd_width: 0,
            num_eus_per_subslice: 0,
            num_subslices_per_slice: 0,
            num_slices: 0,
            timer_resolution: 0,
            timestamp_valid_bits: 0,
            kernel_timestamp_valid_bits: 0,
            uuid: [0; 16],
            name: [0; 256],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ZeCommandQueueGroupProperties {
    stype: ZeStructureType,
    p_next: *mut c_void,
    flags: ZeFlags,
    max_memory_fill_pattern_size: usize,
    num_queues: u32,
}

impl Default for ZeCommandQueueGroupProperties {
    fn default() -> Self {
        Self {
            stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES,
            p_next: ptr::null_mut(),
            flags: 0,
            max_memory_fill_pattern_size: 0,
            num_queues: 0,
        }
    }
}

#[repr(C)]
struct ZeContextDesc {
    stype: ZeStructureType,
    p_next: *const c_void,
    flags: ZeFlags,
}

#[repr(C)]
struct ZeCommandQueueDesc {
    stype: ZeStructureType,
    p_next: *const c_void,
    ordinal: u32,
    index: u32,
    flags: ZeFlags,
    mode: u32,
    priority: u32,
}

#[repr(C)]
struct ZeCommandListDesc {
    stype: ZeStructureType,
    p_next: *const c_void,
    command_queue_group_ordinal: u32,
    flags: ZeFlags,
}

#[repr(C)]
struct ZeHostMemAllocDesc {
    stype: ZeStructureType,
    p_next: *const c_void,
    flags: ZeFlags,
}

#[repr(C)]
struct ZeDeviceMemAllocDesc {
    stype: ZeStructureType,
    p_next: *const c_void,
    flags: ZeFlags,
    ordinal: u32,
}

#[repr(C)]
struct ZeDeviceExternalMemoryProperties {
    stype: ZeStructureType,
    p_next: *mut c_void,
    memory_allocation_import_types: ZeFlags,
    memory_allocation_export_types: ZeFlags,
    image_import_types: ZeFlags,
    image_export_types: ZeFlags,
}

#[repr(C)]
struct ZeMemoryAllocationProperties {
    stype: ZeStructureType,
    p_next: *mut c_void,
    mem_type: u32,
    id: u64,
    page_size: u64,
}

#[repr(C)]
#[cfg_attr(
    not(target_os = "linux"),
    expect(dead_code, reason = "Linux DMA-BUF Level Zero FFI item")
)]
struct ZeExternalMemoryExportDesc {
    stype: ZeStructureType,
    p_next: *const c_void,
    flags: ZeFlags,
}

#[repr(C)]
#[cfg_attr(
    not(target_os = "linux"),
    expect(dead_code, reason = "Linux DMA-BUF Level Zero FFI item")
)]
struct ZeExternalMemoryImportFd {
    stype: ZeStructureType,
    p_next: *const c_void,
    flags: ZeFlags,
    fd: i32,
}

#[repr(C)]
#[cfg_attr(
    not(target_os = "linux"),
    expect(dead_code, reason = "Linux DMA-BUF Level Zero FFI item")
)]
struct ZeExternalMemoryExportFd {
    stype: ZeStructureType,
    p_next: *mut c_void,
    flags: ZeFlags,
    fd: i32,
}

#[repr(C)]
struct ZeModuleDesc {
    stype: ZeStructureType,
    p_next: *const c_void,
    format: u32,
    input_size: usize,
    p_input_module: *const u8,
    p_build_flags: *const c_char,
    p_constants: *const c_void,
}

#[repr(C)]
struct ZeKernelDesc {
    stype: ZeStructureType,
    p_next: *const c_void,
    flags: ZeFlags,
    p_kernel_name: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct ZeGroupCount {
    x: u32,
    y: u32,
    z: u32,
}

// ============================================================================
// Dynamically Loaded Level Zero Function Table
// ============================================================================

type PfnZeInit = unsafe extern "C" fn(ZeFlags) -> ZeResult;
type PfnZeDriverGet = unsafe extern "C" fn(*mut u32, *mut ZeDriverHandle) -> ZeResult;
type PfnZeDeviceGet =
    unsafe extern "C" fn(ZeDriverHandle, *mut u32, *mut ZeDeviceHandle) -> ZeResult;
type PfnZeDeviceGetProperties =
    unsafe extern "C" fn(ZeDeviceHandle, *mut ZeDeviceProperties) -> ZeResult;
type PfnZeDeviceGetCommandQueueGroupProperties =
    unsafe extern "C" fn(ZeDeviceHandle, *mut u32, *mut ZeCommandQueueGroupProperties) -> ZeResult;
type PfnZeContextCreate =
    unsafe extern "C" fn(ZeDriverHandle, *const ZeContextDesc, *mut ZeContextHandle) -> ZeResult;
type PfnZeContextDestroy = unsafe extern "C" fn(ZeContextHandle) -> ZeResult;
type PfnZeCommandQueueCreate = unsafe extern "C" fn(
    ZeContextHandle,
    ZeDeviceHandle,
    *const ZeCommandQueueDesc,
    *mut ZeCommandQueueHandle,
) -> ZeResult;
type PfnZeCommandQueueExecuteCommandLists = unsafe extern "C" fn(
    ZeCommandQueueHandle,
    u32,
    *const ZeCommandListHandle,
    ZeFenceHandle,
) -> ZeResult;
type PfnZeCommandQueueSynchronize = unsafe extern "C" fn(ZeCommandQueueHandle, u64) -> ZeResult;
type PfnZeCommandQueueDestroy = unsafe extern "C" fn(ZeCommandQueueHandle) -> ZeResult;
type PfnZeCommandListCreate = unsafe extern "C" fn(
    ZeContextHandle,
    ZeDeviceHandle,
    *const ZeCommandListDesc,
    *mut ZeCommandListHandle,
) -> ZeResult;
type PfnZeCommandListCreateImmediate = unsafe extern "C" fn(
    ZeContextHandle,
    ZeDeviceHandle,
    *const ZeCommandQueueDesc,
    *mut ZeCommandListHandle,
) -> ZeResult;
type PfnZeCommandListClose = unsafe extern "C" fn(ZeCommandListHandle) -> ZeResult;
type PfnZeCommandListDestroy = unsafe extern "C" fn(ZeCommandListHandle) -> ZeResult;
type PfnZeCommandListAppendLaunchKernel = unsafe extern "C" fn(
    ZeCommandListHandle,
    ZeKernelHandle,
    *const ZeGroupCount,
    ZeEventHandle,
    u32,
    *const ZeEventHandle,
) -> ZeResult;
type PfnZeCommandListAppendBarrier =
    unsafe extern "C" fn(ZeCommandListHandle, ZeEventHandle, u32, *const ZeEventHandle) -> ZeResult;
type PfnZeCommandListAppendWriteGlobalTimestamp = unsafe extern "C" fn(
    ZeCommandListHandle,
    *mut u64,
    ZeEventHandle,
    u32,
    *const ZeEventHandle,
) -> ZeResult;
type PfnZeMemAllocHost = unsafe extern "C" fn(
    ZeContextHandle,
    *const ZeHostMemAllocDesc,
    usize,
    usize,
    *mut *mut c_void,
) -> ZeResult;
type PfnZeMemAllocShared = unsafe extern "C" fn(
    ZeContextHandle,
    *const ZeDeviceMemAllocDesc,
    *const ZeHostMemAllocDesc,
    usize,
    usize,
    ZeDeviceHandle,
    *mut *mut c_void,
) -> ZeResult;
type PfnZeMemAllocDevice = unsafe extern "C" fn(
    ZeContextHandle,
    *const ZeDeviceMemAllocDesc,
    usize,
    usize,
    ZeDeviceHandle,
    *mut *mut c_void,
) -> ZeResult;
type PfnZeMemGetAllocProperties = unsafe extern "C" fn(
    ZeContextHandle,
    *const c_void,
    *mut ZeMemoryAllocationProperties,
    *mut ZeDeviceHandle,
) -> ZeResult;
type PfnZeDeviceGetExternalMemoryProperties =
    unsafe extern "C" fn(ZeDeviceHandle, *mut ZeDeviceExternalMemoryProperties) -> ZeResult;
type PfnZeMemFree = unsafe extern "C" fn(ZeContextHandle, *mut c_void) -> ZeResult;
type PfnZeModuleCreate = unsafe extern "C" fn(
    ZeContextHandle,
    ZeDeviceHandle,
    *const ZeModuleDesc,
    *mut ZeModuleHandle,
    *mut ZeModuleBuildLogHandle,
) -> ZeResult;
type PfnZeModuleDestroy = unsafe extern "C" fn(ZeModuleHandle) -> ZeResult;
type PfnZeModuleBuildLogGetString =
    unsafe extern "C" fn(ZeModuleBuildLogHandle, *mut usize, *mut c_char) -> ZeResult;
type PfnZeModuleBuildLogDestroy = unsafe extern "C" fn(ZeModuleBuildLogHandle) -> ZeResult;
type PfnZeKernelCreate =
    unsafe extern "C" fn(ZeModuleHandle, *const ZeKernelDesc, *mut ZeKernelHandle) -> ZeResult;
type PfnZeKernelDestroy = unsafe extern "C" fn(ZeKernelHandle) -> ZeResult;
type PfnZeKernelSetGroupSize = unsafe extern "C" fn(ZeKernelHandle, u32, u32, u32) -> ZeResult;
type PfnZeKernelSetArgumentValue =
    unsafe extern "C" fn(ZeKernelHandle, u32, usize, *const c_void) -> ZeResult;

struct ZeFns {
    _lib: DynLib,
    ze_init: PfnZeInit,
    ze_driver_get: PfnZeDriverGet,
    ze_device_get: PfnZeDeviceGet,
    ze_device_get_properties: PfnZeDeviceGetProperties,
    ze_device_get_command_queue_group_properties: PfnZeDeviceGetCommandQueueGroupProperties,
    ze_context_create: PfnZeContextCreate,
    ze_context_destroy: PfnZeContextDestroy,
    ze_command_queue_create: PfnZeCommandQueueCreate,
    ze_command_queue_execute_command_lists: PfnZeCommandQueueExecuteCommandLists,
    ze_command_queue_synchronize: PfnZeCommandQueueSynchronize,
    ze_command_queue_destroy: PfnZeCommandQueueDestroy,
    ze_command_list_create: PfnZeCommandListCreate,
    ze_command_list_create_immediate: PfnZeCommandListCreateImmediate,
    ze_command_list_close: PfnZeCommandListClose,
    ze_command_list_destroy: PfnZeCommandListDestroy,
    ze_command_list_append_launch_kernel: PfnZeCommandListAppendLaunchKernel,
    ze_command_list_append_barrier: PfnZeCommandListAppendBarrier,
    ze_command_list_append_write_global_timestamp: PfnZeCommandListAppendWriteGlobalTimestamp,
    ze_mem_alloc_host: PfnZeMemAllocHost,
    ze_mem_alloc_shared: PfnZeMemAllocShared,
    #[cfg_attr(
        not(target_os = "linux"),
        expect(dead_code, reason = "Linux DMA-BUF Level Zero FFI item")
    )]
    ze_mem_alloc_device: Option<PfnZeMemAllocDevice>,
    #[cfg_attr(
        not(target_os = "linux"),
        expect(dead_code, reason = "Linux DMA-BUF Level Zero FFI item")
    )]
    ze_mem_get_alloc_properties: Option<PfnZeMemGetAllocProperties>,
    ze_device_get_external_memory_properties: Option<PfnZeDeviceGetExternalMemoryProperties>,
    ze_mem_free: PfnZeMemFree,
    ze_module_create: PfnZeModuleCreate,
    ze_module_destroy: PfnZeModuleDestroy,
    ze_module_build_log_get_string: PfnZeModuleBuildLogGetString,
    ze_module_build_log_destroy: PfnZeModuleBuildLogDestroy,
    ze_kernel_create: PfnZeKernelCreate,
    ze_kernel_destroy: PfnZeKernelDestroy,
    ze_kernel_set_group_size: PfnZeKernelSetGroupSize,
    ze_kernel_set_argument_value: PfnZeKernelSetArgumentValue,
}

macro_rules! load_ze_sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        // SAFETY: Symbol matches the Level Zero 1.x C ABI and `_lib` outlives all pointers.
        unsafe { $lib.get_symbol::<$ty>($name) }
            .with_context(|| format!("missing Level Zero symbol {}", $name))?
    }};
}

impl ZeFns {
    #[expect(
        clippy::too_many_lines,
        reason = "dynamic dlsym loading of the core Level Zero 1.x C function table"
    )]
    fn load() -> anyhow::Result<Self> {
        let candidates = ["libze_loader.so.1", "libze_loader.so"];
        let mut last_err = None;
        let mut opened = None;
        for name in candidates {
            match DynLib::open(name) {
                Ok(lib) => {
                    opened = Some(lib);
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }
        let lib = opened.ok_or_else(|| {
            last_err.unwrap_or_else(|| anyhow::anyhow!("libze_loader.so.1 not found"))
        })?;

        Ok(Self {
            ze_init: load_ze_sym!(lib, "zeInit", PfnZeInit),
            ze_driver_get: load_ze_sym!(lib, "zeDriverGet", PfnZeDriverGet),
            ze_device_get: load_ze_sym!(lib, "zeDeviceGet", PfnZeDeviceGet),
            ze_device_get_properties: load_ze_sym!(
                lib,
                "zeDeviceGetProperties",
                PfnZeDeviceGetProperties
            ),
            ze_device_get_command_queue_group_properties: load_ze_sym!(
                lib,
                "zeDeviceGetCommandQueueGroupProperties",
                PfnZeDeviceGetCommandQueueGroupProperties
            ),
            ze_context_create: load_ze_sym!(lib, "zeContextCreate", PfnZeContextCreate),
            ze_context_destroy: load_ze_sym!(lib, "zeContextDestroy", PfnZeContextDestroy),
            ze_command_queue_create: load_ze_sym!(
                lib,
                "zeCommandQueueCreate",
                PfnZeCommandQueueCreate
            ),
            ze_command_queue_execute_command_lists: load_ze_sym!(
                lib,
                "zeCommandQueueExecuteCommandLists",
                PfnZeCommandQueueExecuteCommandLists
            ),
            ze_command_queue_synchronize: load_ze_sym!(
                lib,
                "zeCommandQueueSynchronize",
                PfnZeCommandQueueSynchronize
            ),
            ze_command_queue_destroy: load_ze_sym!(
                lib,
                "zeCommandQueueDestroy",
                PfnZeCommandQueueDestroy
            ),
            ze_command_list_create: load_ze_sym!(
                lib,
                "zeCommandListCreate",
                PfnZeCommandListCreate
            ),
            ze_command_list_create_immediate: load_ze_sym!(
                lib,
                "zeCommandListCreateImmediate",
                PfnZeCommandListCreateImmediate
            ),
            ze_command_list_close: load_ze_sym!(lib, "zeCommandListClose", PfnZeCommandListClose),
            ze_command_list_destroy: load_ze_sym!(
                lib,
                "zeCommandListDestroy",
                PfnZeCommandListDestroy
            ),
            ze_command_list_append_launch_kernel: load_ze_sym!(
                lib,
                "zeCommandListAppendLaunchKernel",
                PfnZeCommandListAppendLaunchKernel
            ),
            ze_command_list_append_barrier: load_ze_sym!(
                lib,
                "zeCommandListAppendBarrier",
                PfnZeCommandListAppendBarrier
            ),
            ze_command_list_append_write_global_timestamp: load_ze_sym!(
                lib,
                "zeCommandListAppendWriteGlobalTimestamp",
                PfnZeCommandListAppendWriteGlobalTimestamp
            ),
            ze_mem_alloc_host: load_ze_sym!(lib, "zeMemAllocHost", PfnZeMemAllocHost),
            ze_mem_alloc_shared: load_ze_sym!(lib, "zeMemAllocShared", PfnZeMemAllocShared),
            // SAFETY: Optional Level Zero 1.x symbols match their C ABI; `_lib` outlives them.
            ze_mem_alloc_device: unsafe {
                lib.get_symbol::<PfnZeMemAllocDevice>("zeMemAllocDevice")
            }
            .ok(),
            // SAFETY: Optional Level Zero 1.x symbols match their C ABI; `_lib` outlives them.
            ze_mem_get_alloc_properties: unsafe {
                lib.get_symbol::<PfnZeMemGetAllocProperties>("zeMemGetAllocProperties")
            }
            .ok(),
            // SAFETY: Optional Level Zero 1.x symbols match their C ABI; `_lib` outlives them.
            ze_device_get_external_memory_properties: unsafe {
                lib.get_symbol::<PfnZeDeviceGetExternalMemoryProperties>(
                    "zeDeviceGetExternalMemoryProperties",
                )
            }
            .ok(),
            ze_mem_free: load_ze_sym!(lib, "zeMemFree", PfnZeMemFree),
            ze_module_create: load_ze_sym!(lib, "zeModuleCreate", PfnZeModuleCreate),
            ze_module_destroy: load_ze_sym!(lib, "zeModuleDestroy", PfnZeModuleDestroy),
            ze_module_build_log_get_string: load_ze_sym!(
                lib,
                "zeModuleBuildLogGetString",
                PfnZeModuleBuildLogGetString
            ),
            ze_module_build_log_destroy: load_ze_sym!(
                lib,
                "zeModuleBuildLogDestroy",
                PfnZeModuleBuildLogDestroy
            ),
            ze_kernel_create: load_ze_sym!(lib, "zeKernelCreate", PfnZeKernelCreate),
            ze_kernel_destroy: load_ze_sym!(lib, "zeKernelDestroy", PfnZeKernelDestroy),
            ze_kernel_set_group_size: load_ze_sym!(
                lib,
                "zeKernelSetGroupSize",
                PfnZeKernelSetGroupSize
            ),
            ze_kernel_set_argument_value: load_ze_sym!(
                lib,
                "zeKernelSetArgumentValue",
                PfnZeKernelSetArgumentValue
            ),
            _lib: lib,
        })
    }
}

fn ze_check(res: ZeResult, op: &str) -> anyhow::Result<()> {
    if res == ZE_RESULT_SUCCESS {
        Ok(())
    } else {
        bail!("{op} failed with ze_result_t = 0x{res:08x}")
    }
}

// ============================================================================
// Public Device Info & OpenCL-C → SPIR-V Compiler Helpers
// ============================================================================

/// Hardware metadata queried from the selected Level Zero GPU device.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LevelZeroDeviceInfo {
    /// Device name reported by Level Zero (e.g. `"Intel(R) Iris(R) Xe Graphics"`).
    pub device_name: String,
    /// PCI vendor ID (`0x8086` for Intel).
    pub vendor_id: u32,
    /// PCI device ID (e.g. `0xa7a0` for Raptor Lake Iris Xe).
    pub device_id: u32,
    /// Integrated GPU sharing host DRAM (zero-copy USM host memory).
    pub is_integrated: bool,
    /// Maximum reported GPU core clock in MHz.
    pub core_clock_mhz: u32,
    /// Number of hardware slices.
    pub num_slices: u32,
    /// Number of subslices per slice.
    pub num_subslices_per_slice: u32,
    /// Number of Execution Units per subslice.
    pub num_eus_per_subslice: u32,
    /// Total Execution Units (`slices * subslices * eus_per_subslice`).
    pub total_eus: u32,
    /// Hardware threads per EU.
    pub threads_per_eu: u32,
    /// Physical EU SIMD width.
    pub physical_eu_simd_width: u32,
    /// Global timestamp tick period in nanoseconds (e.g. `52` ns on Iris Xe).
    pub timer_resolution_ns: u64,
    /// Number of valid bits in global timestamp values (e.g. `36`).
    pub timestamp_valid_bits: u32,
    /// Compute command queue group ordinal.
    pub compute_queue_ordinal: u32,
}

/// External memory `DMA-BUF` capabilities reported by `zeDeviceGetExternalMemoryProperties`.
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors the four independent DMA-BUF import/export capability bits from Level Zero"
)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LevelZeroExternalMemoryProperties {
    /// Device supports importing Linux `DMA-BUF` file descriptors as memory allocations.
    pub mem_import_dmabuf: bool,
    /// Device supports exporting memory allocations as Linux `DMA-BUF` file descriptors.
    pub mem_export_dmabuf: bool,
    /// Device supports importing Linux `DMA-BUF` file descriptors as Level Zero images.
    pub image_import_dmabuf: bool,
    /// Device supports exporting Level Zero images as Linux `DMA-BUF` file descriptors.
    pub image_export_dmabuf: bool,
}

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempWorkDir {
    path: PathBuf,
}

impl TempWorkDir {
    fn new(prefix: &str) -> anyhow::Result<Self> {
        let id = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), id));
        fs::create_dir_all(&path)
            .with_context(|| format!("failed to create temp dir {}", path.display()))?;
        Ok(Self { path })
    }
}

impl Drop for TempWorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn find_in_path(names: &[&str]) -> Option<PathBuf> {
    let path_env = std::env::var_os("PATH")?;
    for name in names {
        for dir in std::env::split_paths(&path_env) {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Locates a matching `(clang, llvm-spirv)` pair capable of compiling OpenCL-C 2.0 +
/// `cl_intel_subgroups` into SPIR-V for Level Zero.
#[must_use]
pub fn find_opencl_spirv_compiler() -> Option<(PathBuf, PathBuf)> {
    for ver in ["18", "19", "17", "16"] {
        let clang_name = format!("clang-{ver}");
        let spirv_name = format!("llvm-spirv-{ver}");
        if let (Some(c), Some(s)) = (find_in_path(&[&clang_name]), find_in_path(&[&spirv_name])) {
            return Some((c, s));
        }
    }
    let clang = find_in_path(&["clang"])?;
    let spirv = find_in_path(&["llvm-spirv"])?;
    Some((clang, spirv))
}

/// Compiles OpenCL-C 2.0/3.0 source (with `cl_khr_fp16`, `cl_intel_subgroups`, and optional
/// `cl_khr_integer_dot_product` for Gen12 `dp4a`) into SPIR-V bytes via `clang -cc1` + `llvm-spirv`.
pub fn compile_opencl_to_spirv(source: &str) -> anyhow::Result<Vec<u8>> {
    let (clang, llvm_spirv) = find_opencl_spirv_compiler().ok_or_else(|| {
        anyhow::anyhow!("OpenCL-C → SPIR-V toolchain (clang-18 + llvm-spirv-18) not found in PATH")
    })?;

    let needs_dp4a = source.contains("4x8packed");
    let work = TempWorkDir::new("laminar_l0_cl")?;
    let cl_path = work.path.join("kernel.cl");
    let bc_path = work.path.join("kernel.bc");
    let spv_path = work.path.join("kernel.spv");
    fs::write(&cl_path, source).context("failed to write temporary OpenCL-C source")?;

    let cl_std = if needs_dp4a {
        "-cl-std=CL3.0"
    } else {
        "-cl-std=CL2.0"
    };
    let cl_ext = if needs_dp4a {
        "-cl-ext=+cl_khr_fp16,+cl_intel_subgroups,+cl_intel_subgroups_short,+cl_khr_integer_dot_product,+__opencl_c_integer_dot_product_input_4x8bit_packed"
    } else {
        "-cl-ext=+cl_khr_fp16,+cl_intel_subgroups,+cl_intel_subgroups_short"
    };

    let clang_out = Command::new(&clang)
        .args([
            "-cc1",
            "-emit-llvm-bc",
            "-triple",
            "spir64-unknown-unknown",
            cl_std,
            cl_ext,
            "-finclude-default-header",
            "-O2",
        ])
        .arg(&cl_path)
        .arg("-o")
        .arg(&bc_path)
        .output()
        .with_context(|| format!("failed to spawn {}", clang.display()))?;

    if !clang_out.status.success() {
        let stderr = String::from_utf8_lossy(&clang_out.stderr);
        bail!("clang OpenCL-C compilation failed:\n{stderr}");
    }

    let spv_ext = if needs_dp4a {
        "--spirv-ext=+SPV_INTEL_subgroups,+SPV_KHR_integer_dot_product"
    } else {
        "--spirv-ext=+SPV_INTEL_subgroups"
    };
    let mut spirv_cmd = Command::new(&llvm_spirv);
    if needs_dp4a {
        spirv_cmd.arg("--spirv-max-version=1.4");
    }
    let spirv_out = spirv_cmd
        .arg(spv_ext)
        .arg(&bc_path)
        .arg("-o")
        .arg(&spv_path)
        .output()
        .with_context(|| format!("failed to spawn {}", llvm_spirv.display()))?;

    if !spirv_out.status.success() {
        let stderr = String::from_utf8_lossy(&spirv_out.stderr);
        bail!("llvm-spirv translation failed:\n{stderr}");
    }

    let bytes = fs::read(&spv_path).context("failed to read compiled Level Zero SPIR-V")?;
    validate_spirv_header(&bytes)?;
    Ok(bytes)
}

/// Compiles OpenCL-C 2.0/3.0 source to SPIR-V with persistent on-disk [`KernelCache`] lookup.
pub fn compile_opencl_cached(source: &str) -> anyhow::Result<Vec<u8>> {
    let cache = KernelCache::default_dir().ok();
    let cache_path = cache.as_ref().map(|c| {
        let prefix = if source.contains("4x8packed") {
            "opencl30_spv_intel_subgroups_dp4a_v1"
        } else {
            "opencl20_spv_intel_subgroups_v1"
        };
        let key_material = format!("{prefix}\n{source}");
        c.artifact_path("l0-spirv", &key_material, "spv")
    });
    if let (Some(c), Some(path)) = (&cache, &cache_path)
        && let Some(hit) = c.get_bytes(path)
        && validate_spirv_header(&hit).is_ok()
    {
        return Ok(hit);
    }
    let spirv = compile_opencl_to_spirv(source)?;
    if let (Some(c), Some(path)) = (&cache, &cache_path) {
        let _ = c.put_bytes(path, &spirv);
    }
    Ok(spirv)
}

fn validate_spirv_header(bytes: &[u8]) -> anyhow::Result<()> {
    ensure!(
        bytes.len() >= 20 && bytes.len().is_multiple_of(4),
        "invalid SPIR-V binary length: {} bytes",
        bytes.len()
    );
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    ensure!(
        magic == 0x0723_0203,
        "invalid SPIR-V magic word 0x{magic:08x} (expected 0x07230203)"
    );
    Ok(())
}

// ============================================================================
// Runtime Core State
// ============================================================================

struct LevelZeroInner {
    fns: ZeFns,
    _driver: ZeDriverHandle,
    device: ZeDeviceHandle,
    context: ZeContextHandle,
    queue: ZeCommandQueueHandle,
    info: LevelZeroDeviceInfo,
}

// SAFETY: Level Zero context/device/queue handles are synchronized by the caller / runtime API.
unsafe impl Send for LevelZeroInner {}
// SAFETY: Level Zero runtime methods synchronize mutable queue access or use immutable handles.
unsafe impl Sync for LevelZeroInner {}

impl Drop for LevelZeroInner {
    fn drop(&mut self) {
        // SAFETY: Handles were created by this instance and destroyed in reverse dependency order.
        unsafe {
            let _ = (self.fns.ze_command_queue_destroy)(self.queue);
            let _ = (self.fns.ze_context_destroy)(self.context);
        }
    }
}

/// Live Intel Level Zero compute runtime handle.
#[derive(Clone)]
pub struct LevelZeroRuntime {
    inner: Arc<LevelZeroInner>,
}

impl LevelZeroRuntime {
    /// Returns `true` if `libze_loader.so.1` loads and exposes at least one Level Zero GPU device.
    /// Safe to call on macOS and non-Intel systems (never panics).
    #[must_use]
    pub fn is_available() -> bool {
        Self::probe_gpu().is_ok()
    }

    #[expect(
        clippy::too_many_lines,
        reason = "enumerates Level Zero drivers, GPU devices, properties, and compute queue ordinals"
    )]
    fn probe_gpu() -> anyhow::Result<(ZeFns, ZeDriverHandle, ZeDeviceHandle, LevelZeroDeviceInfo)> {
        let fns = ZeFns::load()?;
        // SAFETY: `zeInit(0)` initializes the Level Zero loader and available drivers.
        ze_check(unsafe { (fns.ze_init)(0) }, "zeInit")?;

        let mut driver_count = 0u32;
        // SAFETY: Querying driver count with null output pointer.
        ze_check(
            unsafe { (fns.ze_driver_get)(&raw mut driver_count, ptr::null_mut()) },
            "zeDriverGet(count)",
        )?;
        ensure!(driver_count > 0, "no Level Zero drivers found");

        let mut drivers = vec![ptr::null_mut(); driver_count as usize];
        // SAFETY: `drivers` has capacity `driver_count`.
        ze_check(
            unsafe { (fns.ze_driver_get)(&raw mut driver_count, drivers.as_mut_ptr()) },
            "zeDriverGet(list)",
        )?;

        let mut best: Option<(i32, ZeDriverHandle, ZeDeviceHandle, ZeDeviceProperties)> = None;
        for &drv in &drivers {
            let mut dev_count = 0u32;
            // SAFETY: Querying device count for `drv`.
            if unsafe { (fns.ze_device_get)(drv, &raw mut dev_count, ptr::null_mut()) }
                != ZE_RESULT_SUCCESS
                || dev_count == 0
            {
                continue;
            }
            let mut devs = vec![ptr::null_mut(); dev_count as usize];
            // SAFETY: `devs` has capacity `dev_count`.
            if unsafe { (fns.ze_device_get)(drv, &raw mut dev_count, devs.as_mut_ptr()) }
                != ZE_RESULT_SUCCESS
            {
                continue;
            }
            for &dev in &devs {
                let mut props = ZeDeviceProperties::default();
                // SAFETY: `props` has `stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES`.
                if unsafe { (fns.ze_device_get_properties)(dev, &raw mut props) }
                    != ZE_RESULT_SUCCESS
                {
                    continue;
                }
                if props.device_type != ZE_DEVICE_TYPE_GPU {
                    continue;
                }
                let score = if props.vendor_id == INTEL_VENDOR_ID {
                    100
                } else {
                    10
                } + i32::from((props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED) != 0);
                if best.as_ref().is_none_or(|b| score > b.0) {
                    best = Some((score, drv, dev, props));
                }
            }
        }

        let (_, driver, device, props) =
            best.ok_or_else(|| anyhow::anyhow!("no Level Zero GPU device found"))?;

        // Find compute queue group ordinal.
        let mut qg_count = 0u32;
        // SAFETY: Querying command queue group count.
        ze_check(
            unsafe {
                (fns.ze_device_get_command_queue_group_properties)(
                    device,
                    &raw mut qg_count,
                    ptr::null_mut(),
                )
            },
            "zeDeviceGetCommandQueueGroupProperties(count)",
        )?;
        let mut qg_props = vec![ZeCommandQueueGroupProperties::default(); qg_count as usize];
        if qg_count > 0 {
            // SAFETY: `qg_props` has capacity `qg_count`.
            ze_check(
                unsafe {
                    (fns.ze_device_get_command_queue_group_properties)(
                        device,
                        &raw mut qg_count,
                        qg_props.as_mut_ptr(),
                    )
                },
                "zeDeviceGetCommandQueueGroupProperties(list)",
            )?;
        }
        let compute_queue_ordinal = qg_props
            .iter()
            .position(|g| (g.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) != 0)
            .unwrap_or(0) as u32;

        // SAFETY: `props.name` is a NUL-terminated 256-byte C char array populated by Level Zero.
        let device_name = unsafe { CStr::from_ptr(props.name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let total_eus = props
            .num_slices
            .saturating_mul(props.num_subslices_per_slice)
            .saturating_mul(props.num_eus_per_subslice);

        let info = LevelZeroDeviceInfo {
            device_name,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            is_integrated: (props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED) != 0,
            core_clock_mhz: props.core_clock_rate,
            num_slices: props.num_slices,
            num_subslices_per_slice: props.num_subslices_per_slice,
            num_eus_per_subslice: props.num_eus_per_subslice,
            total_eus,
            threads_per_eu: props.num_threads_per_eu,
            physical_eu_simd_width: props.physical_eu_simd_width,
            timer_resolution_ns: props.timer_resolution,
            timestamp_valid_bits: props.timestamp_valid_bits,
            compute_queue_ordinal,
        };

        Ok((fns, driver, device, info))
    }

    /// Initializes the Level Zero runtime targeting the best available Intel GPU device.
    pub fn new() -> anyhow::Result<Self> {
        let (fns, driver, device, info) = Self::probe_gpu()?;

        let ctx_desc = ZeContextDesc {
            stype: ZE_STRUCTURE_TYPE_CONTEXT_DESC,
            p_next: ptr::null(),
            flags: 0,
        };
        let mut context: ZeContextHandle = ptr::null_mut();
        // SAFETY: Valid driver and descriptor.
        ze_check(
            unsafe { (fns.ze_context_create)(driver, &raw const ctx_desc, &raw mut context) },
            "zeContextCreate",
        )?;

        let q_desc = ZeCommandQueueDesc {
            stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
            p_next: ptr::null(),
            ordinal: info.compute_queue_ordinal,
            index: 0,
            flags: 0,
            mode: ZE_COMMAND_QUEUE_MODE_DEFAULT,
            priority: ZE_COMMAND_QUEUE_PRIORITY_NORMAL,
        };
        let mut queue: ZeCommandQueueHandle = ptr::null_mut();
        // SAFETY: Valid context, device, and queue descriptor.
        let q_res = unsafe {
            (fns.ze_command_queue_create)(context, device, &raw const q_desc, &raw mut queue)
        };
        if q_res != ZE_RESULT_SUCCESS {
            // SAFETY: Clean up created context on failure.
            unsafe {
                let _ = (fns.ze_context_destroy)(context);
            }
            ze_check(q_res, "zeCommandQueueCreate")?;
        }

        Ok(Self {
            inner: Arc::new(LevelZeroInner {
                fns,
                _driver: driver,
                device,
                context,
                queue,
                info,
            }),
        })
    }

    /// Returns queried hardware properties of the active Level Zero GPU.
    #[must_use]
    pub fn device_info(&self) -> &LevelZeroDeviceInfo {
        &self.inner.info
    }

    /// Allocates unified zero-copy host USM memory (`zeMemAllocHost`, 64-byte aligned, zeroed).
    pub fn alloc_host(&self, byte_len: usize) -> anyhow::Result<LevelZeroBuffer> {
        let alloc_bytes = byte_len.max(16);
        let desc = ZeHostMemAllocDesc {
            stype: ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
            p_next: ptr::null(),
            flags: 0,
        };
        let mut ptr_out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid context and host allocation descriptor.
        ze_check(
            unsafe {
                (self.inner.fns.ze_mem_alloc_host)(
                    self.inner.context,
                    &raw const desc,
                    alloc_bytes,
                    64,
                    &raw mut ptr_out,
                )
            },
            "zeMemAllocHost",
        )?;
        // SAFETY: `ptr_out` is a valid host-accessible allocation of `alloc_bytes`.
        unsafe {
            ptr::write_bytes(ptr_out.cast::<u8>(), 0, alloc_bytes);
        }
        Ok(LevelZeroBuffer {
            rt: Arc::clone(&self.inner),
            ptr: ptr_out,
            byte_len: alloc_bytes,
            is_shared: false,
            is_device_only: false,
        })
    }

    /// Allocates unified USM shared memory (`zeMemAllocShared`, 64-byte aligned, zeroed).
    pub fn alloc_shared(&self, byte_len: usize) -> anyhow::Result<LevelZeroBuffer> {
        let alloc_bytes = byte_len.max(16);
        let dev_desc = ZeDeviceMemAllocDesc {
            stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
            p_next: ptr::null(),
            flags: 0,
            ordinal: 0,
        };
        let host_desc = ZeHostMemAllocDesc {
            stype: ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
            p_next: ptr::null(),
            flags: 0,
        };
        let mut ptr_out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid context, descriptors, and device handle.
        ze_check(
            unsafe {
                (self.inner.fns.ze_mem_alloc_shared)(
                    self.inner.context,
                    &raw const dev_desc,
                    &raw const host_desc,
                    alloc_bytes,
                    64,
                    self.inner.device,
                    &raw mut ptr_out,
                )
            },
            "zeMemAllocShared",
        )?;
        // SAFETY: `ptr_out` is a valid host/device-accessible allocation of `alloc_bytes`.
        unsafe {
            ptr::write_bytes(ptr_out.cast::<u8>(), 0, alloc_bytes);
        }
        Ok(LevelZeroBuffer {
            rt: Arc::clone(&self.inner),
            ptr: ptr_out,
            byte_len: alloc_bytes,
            is_shared: true,
            is_device_only: false,
        })
    }

    /// Queries device `DMA-BUF` external memory import/export capabilities.
    pub fn external_memory_properties(&self) -> anyhow::Result<LevelZeroExternalMemoryProperties> {
        let Some(query_fn) = self.inner.fns.ze_device_get_external_memory_properties else {
            return Ok(LevelZeroExternalMemoryProperties::default());
        };
        let mut props = ZeDeviceExternalMemoryProperties {
            stype: ZE_STRUCTURE_TYPE_DEVICE_EXTERNAL_MEMORY_PROPERTIES,
            p_next: ptr::null_mut(),
            memory_allocation_import_types: 0,
            memory_allocation_export_types: 0,
            image_import_types: 0,
            image_export_types: 0,
        };
        // SAFETY: Valid device handle and initialized `ze_device_external_memory_properties_t`.
        ze_check(
            unsafe { query_fn(self.inner.device, &raw mut props) },
            "zeDeviceGetExternalMemoryProperties",
        )?;
        Ok(LevelZeroExternalMemoryProperties {
            mem_import_dmabuf: (props.memory_allocation_import_types
                & ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF)
                != 0,
            mem_export_dmabuf: (props.memory_allocation_export_types
                & ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF)
                != 0,
            image_import_dmabuf: (props.image_import_types & ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF)
                != 0,
            image_export_dmabuf: (props.image_export_types & ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF)
                != 0,
        })
    }

    /// Imports an external Linux `DMA-BUF` file descriptor (e.g. exported from a VA-API GPU
    /// surface via `vaExportSurfaceHandle`) into Level Zero device memory without copying.
    ///
    /// The caller retains ownership of `fd` and must keep it valid until the returned
    /// [`LevelZeroExternalMemory`] is dropped (the wrapper does not close an imported `fd`).
    #[cfg(target_os = "linux")]
    pub fn import_dmabuf(
        &self,
        fd: i32,
        byte_len: usize,
    ) -> anyhow::Result<LevelZeroExternalMemory> {
        ensure!(fd >= 0, "invalid DMA-BUF fd {fd}");
        ensure!(byte_len > 0, "DMA-BUF byte_len must be positive");
        let alloc_device = self
            .inner
            .fns
            .ze_mem_alloc_device
            .context("Level Zero driver missing zeMemAllocDevice")?;
        let import_fd = ZeExternalMemoryImportFd {
            stype: ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD,
            p_next: ptr::null(),
            flags: ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF,
            fd,
        };
        let dev_desc = ZeDeviceMemAllocDesc {
            stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
            p_next: (&raw const import_fd).cast::<c_void>(),
            flags: 0,
            ordinal: 0,
        };
        let mut ptr_out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid Level Zero context, device, and `ze_external_memory_import_fd_t` chain.
        ze_check(
            unsafe {
                alloc_device(
                    self.inner.context,
                    &raw const dev_desc,
                    byte_len,
                    4096,
                    self.inner.device,
                    &raw mut ptr_out,
                )
            },
            "zeMemAllocDevice(ZE_EXTERNAL_MEMORY_IMPORT_FD)",
        )?;
        Ok(LevelZeroExternalMemory {
            buffer: LevelZeroBuffer {
                rt: Arc::clone(&self.inner),
                ptr: ptr_out,
                byte_len,
                is_shared: false,
                is_device_only: true,
            },
            dmabuf_fd: fd,
        })
    }

    /// Non-Linux stub returning a clean error without runtime overhead.
    #[cfg(not(target_os = "linux"))]
    pub fn import_dmabuf(
        &self,
        _fd: i32,
        _byte_len: usize,
    ) -> anyhow::Result<LevelZeroExternalMemory> {
        bail!("Level Zero DMA-BUF import is only supported on Linux")
    }

    /// Allocates page-aligned exportable Level Zero device memory and exports it as a Linux
    /// `DMA-BUF` file descriptor whose lifetime is tied to the allocation (`zeMemFree` closes
    /// the driver-owned descriptor when [`LevelZeroExternalMemory`] is dropped).
    #[cfg(target_os = "linux")]
    pub fn export_dmabuf(&self, byte_len: usize) -> anyhow::Result<LevelZeroExternalMemory> {
        ensure!(byte_len > 0, "DMA-BUF byte_len must be positive");
        let alloc_bytes = byte_len.div_ceil(4096) * 4096;
        let alloc_device = self
            .inner
            .fns
            .ze_mem_alloc_device
            .context("Level Zero driver missing zeMemAllocDevice")?;
        let get_props = self
            .inner
            .fns
            .ze_mem_get_alloc_properties
            .context("Level Zero driver missing zeMemGetAllocProperties")?;
        let export_desc = ZeExternalMemoryExportDesc {
            stype: ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC,
            p_next: ptr::null(),
            flags: ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF,
        };
        let dev_desc = ZeDeviceMemAllocDesc {
            stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
            p_next: (&raw const export_desc).cast::<c_void>(),
            flags: 0,
            ordinal: 0,
        };
        let mut ptr_out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid context, device, and `ze_external_memory_export_desc_t` chain.
        ze_check(
            unsafe {
                alloc_device(
                    self.inner.context,
                    &raw const dev_desc,
                    alloc_bytes,
                    4096,
                    self.inner.device,
                    &raw mut ptr_out,
                )
            },
            "zeMemAllocDevice(ZE_EXTERNAL_MEMORY_EXPORT_DESC)",
        )?;
        let buffer = LevelZeroBuffer {
            rt: Arc::clone(&self.inner),
            ptr: ptr_out,
            byte_len: alloc_bytes,
            is_shared: false,
            is_device_only: true,
        };
        let mut export_fd = ZeExternalMemoryExportFd {
            stype: ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD,
            p_next: ptr::null_mut(),
            flags: ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF,
            fd: -1,
        };
        let mut alloc_props = ZeMemoryAllocationProperties {
            stype: ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES,
            p_next: (&raw mut export_fd).cast::<c_void>(),
            mem_type: 0,
            id: 0,
            page_size: 0,
        };
        // SAFETY: `ptr_out` is owned by `buffer` (freed on early error drop) and `alloc_props` chains `export_fd`.
        ze_check(
            unsafe {
                get_props(
                    self.inner.context,
                    ptr_out,
                    &raw mut alloc_props,
                    ptr::null_mut(),
                )
            },
            "zeMemGetAllocProperties(ZE_EXTERNAL_MEMORY_EXPORT_FD)",
        )?;
        ensure!(
            export_fd.fd >= 0,
            "zeMemGetAllocProperties returned invalid DMA-BUF fd {}",
            export_fd.fd
        );
        Ok(LevelZeroExternalMemory {
            buffer,
            dmabuf_fd: export_fd.fd,
        })
    }

    /// Non-Linux stub returning a clean error without runtime overhead.
    #[cfg(not(target_os = "linux"))]
    pub fn export_dmabuf(&self, _byte_len: usize) -> anyhow::Result<LevelZeroExternalMemory> {
        bail!("Level Zero DMA-BUF export is only supported on Linux")
    }

    /// Allocates a host USM buffer initialized with `data` (`f32`).
    pub fn alloc_host_f32(&self, data: &[f32]) -> anyhow::Result<LevelZeroBuffer> {
        let mut buf = self.alloc_host(std::mem::size_of_val(data))?;
        buf.write_f32(data)?;
        Ok(buf)
    }

    /// Allocates a host USM buffer initialized with `data` (`u16` / IEEE FP16 bits).
    pub fn alloc_host_u16(&self, data: &[u16]) -> anyhow::Result<LevelZeroBuffer> {
        let mut buf = self.alloc_host(std::mem::size_of_val(data))?;
        buf.write_u16(data)?;
        Ok(buf)
    }

    /// Allocates a host USM buffer initialized with `data` (`u32`).
    pub fn alloc_host_u32(&self, data: &[u32]) -> anyhow::Result<LevelZeroBuffer> {
        let buf = self.alloc_host(std::mem::size_of_val(data))?;
        let bytes = std::mem::size_of_val(data);
        // SAFETY: `data` is contiguous `u32` and `buf` was allocated for `bytes`.
        unsafe {
            ptr::copy_nonoverlapping(
                data.as_ptr().cast::<u8>(),
                buf.device_ptr().cast::<u8>(),
                bytes,
            );
        }
        Ok(buf)
    }

    /// Allocates a host USM buffer initialized with `data` (`u8`).
    pub fn alloc_host_bytes(&self, data: &[u8]) -> anyhow::Result<LevelZeroBuffer> {
        let mut buf = self.alloc_host(data.len())?;
        buf.write_bytes(data)?;
        Ok(buf)
    }

    /// Allocates a shared USM buffer initialized with `data` (`f32`).
    pub fn alloc_shared_f32(&self, data: &[f32]) -> anyhow::Result<LevelZeroBuffer> {
        let mut buf = self.alloc_shared(std::mem::size_of_val(data))?;
        buf.write_f32(data)?;
        Ok(buf)
    }

    /// Allocates a shared USM buffer initialized with `data` (`u16`).
    pub fn alloc_shared_u16(&self, data: &[u16]) -> anyhow::Result<LevelZeroBuffer> {
        let mut buf = self.alloc_shared(std::mem::size_of_val(data))?;
        buf.write_u16(data)?;
        Ok(buf)
    }

    /// Loads a SPIR-V binary into a Level Zero module (`ZE_MODULE_FORMAT_IL_SPIRV`).
    pub fn create_module_from_spirv(&self, spirv: &[u8]) -> anyhow::Result<Arc<LevelZeroModule>> {
        self.create_module_from_spirv_with_flags(spirv, None)
    }

    /// Loads a SPIR-V binary with optional Intel IGC build flags (e.g. `"-ze-opt-level=2"`).
    pub fn create_module_from_spirv_with_flags(
        &self,
        spirv: &[u8],
        build_flags: Option<&str>,
    ) -> anyhow::Result<Arc<LevelZeroModule>> {
        validate_spirv_header(spirv)?;
        let flags_cstr = build_flags
            .map(CString::new)
            .transpose()
            .context("Level Zero module build flags contain NUL")?;

        let desc = ZeModuleDesc {
            stype: ZE_STRUCTURE_TYPE_MODULE_DESC,
            p_next: ptr::null(),
            format: ZE_MODULE_FORMAT_IL_SPIRV,
            input_size: spirv.len(),
            p_input_module: spirv.as_ptr(),
            p_build_flags: flags_cstr.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
            p_constants: ptr::null(),
        };

        let mut module: ZeModuleHandle = ptr::null_mut();
        let mut build_log: ZeModuleBuildLogHandle = ptr::null_mut();
        // SAFETY: Valid context, device, and module descriptor pointing to `spirv`.
        let res = unsafe {
            (self.inner.fns.ze_module_create)(
                self.inner.context,
                self.inner.device,
                &raw const desc,
                &raw mut module,
                &raw mut build_log,
            )
        };

        let log_text = if build_log.is_null() {
            String::new()
        } else {
            let mut log_len = 0usize;
            // SAFETY: Querying build log string size.
            let _ = unsafe {
                (self.inner.fns.ze_module_build_log_get_string)(
                    build_log,
                    &raw mut log_len,
                    ptr::null_mut(),
                )
            };
            let text = if log_len > 1 {
                let mut buf = vec![0u8; log_len];
                // SAFETY: Reading build log into `buf` of size `log_len`.
                let _ = unsafe {
                    (self.inner.fns.ze_module_build_log_get_string)(
                        build_log,
                        &raw mut log_len,
                        buf.as_mut_ptr().cast::<c_char>(),
                    )
                };
                String::from_utf8_lossy(&buf)
                    .trim_end_matches('\0')
                    .to_owned()
            } else {
                String::new()
            };
            // SAFETY: Destroying build log handle created by `zeModuleCreate`.
            unsafe {
                let _ = (self.inner.fns.ze_module_build_log_destroy)(build_log);
            }
            text
        };

        if res != ZE_RESULT_SUCCESS {
            bail!("zeModuleCreate failed with 0x{res:08x}: {log_text}");
        }

        Ok(Arc::new(LevelZeroModule {
            rt: Arc::clone(&self.inner),
            handle: module,
        }))
    }

    /// Compiles OpenCL-C 2.0/3.0 source (cached on disk as SPIR-V) and creates a Level Zero module.
    pub fn compile_opencl_module(&self, source: &str) -> anyhow::Result<Arc<LevelZeroModule>> {
        let spirv = compile_opencl_cached(source)?;
        self.create_module_from_spirv_with_flags(&spirv, Some("-ze-opt-level=2"))
    }

    /// Creates a synchronous immediate command list (`zeCommandListCreateImmediate`) for
    /// ultra-low-latency direct single-kernel submission without explicit queue submit.
    pub fn create_immediate_list(&self) -> anyhow::Result<LevelZeroImmediateList> {
        let desc = ZeCommandQueueDesc {
            stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
            p_next: ptr::null(),
            ordinal: self.inner.info.compute_queue_ordinal,
            index: 0,
            flags: 0,
            mode: ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS,
            priority: ZE_COMMAND_QUEUE_PRIORITY_NORMAL,
        };
        let mut cmd_list: ZeCommandListHandle = ptr::null_mut();
        // SAFETY: Valid context, device, and queue descriptor.
        ze_check(
            unsafe {
                (self.inner.fns.ze_command_list_create_immediate)(
                    self.inner.context,
                    self.inner.device,
                    &raw const desc,
                    &raw mut cmd_list,
                )
            },
            "zeCommandListCreateImmediate",
        )?;
        Ok(LevelZeroImmediateList {
            rt: Arc::clone(&self.inner),
            handle: cmd_list,
        })
    }

    /// Begins recording a reusable pre-recorded Level Zero command list ([`LevelZeroGraph`]).
    pub fn begin_graph(&self, enable_timestamps: bool) -> anyhow::Result<LevelZeroGraphBuilder> {
        let desc = ZeCommandListDesc {
            stype: ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
            p_next: ptr::null(),
            command_queue_group_ordinal: self.inner.info.compute_queue_ordinal,
            flags: 0,
        };
        let mut cmd_list: ZeCommandListHandle = ptr::null_mut();
        // SAFETY: Valid context, device, and command list descriptor.
        ze_check(
            unsafe {
                (self.inner.fns.ze_command_list_create)(
                    self.inner.context,
                    self.inner.device,
                    &raw const desc,
                    &raw mut cmd_list,
                )
            },
            "zeCommandListCreate",
        )?;

        let timestamp_buf = if enable_timestamps {
            let buf = self.alloc_host(64 * 8)?;
            let ts_start = buf.device_ptr().cast::<u64>();
            // SAFETY: `ts_start` points to slot 0 of a valid 64-slot USM host timestamp buffer.
            ze_check(
                unsafe {
                    (self.inner.fns.ze_command_list_append_write_global_timestamp)(
                        cmd_list,
                        ts_start,
                        ptr::null_mut(),
                        0,
                        ptr::null(),
                    )
                },
                "zeCommandListAppendWriteGlobalTimestamp(start)",
            )?;
            Some(buf)
        } else {
            None
        };

        Ok(LevelZeroGraphBuilder {
            rt: Arc::clone(&self.inner),
            cmd_list,
            kernels: Vec::new(),
            timestamp_buf,
            timestamp_labels: Vec::new(),
            dispatch_count: 0,
        })
    }
}

// ============================================================================
// Unified USM Buffer
// ============================================================================

/// Zero-copy Unified Shared Memory (host, shared, or imported/exported external device memory)
/// buffer accessible by the Intel GPU.
pub struct LevelZeroBuffer {
    rt: Arc<LevelZeroInner>,
    ptr: *mut c_void,
    byte_len: usize,
    is_shared: bool,
    is_device_only: bool,
}

/// RAII handle for external `DMA-BUF` memory imported into or exported from Level Zero.
///
/// Dropping frees the Level Zero allocation via `zeMemFree` (which also releases driver-owned
/// exported `DMA-BUF` descriptors; for imported descriptors, the caller retains fd ownership).
pub struct LevelZeroExternalMemory {
    buffer: LevelZeroBuffer,
    dmabuf_fd: i32,
}

impl LevelZeroExternalMemory {
    /// Underlying Level Zero GPU buffer suitable for [`LevelZeroArg::Buffer`] /
    /// [`LevelZeroArg::BufferOffset`].
    #[must_use]
    pub const fn buffer(&self) -> &LevelZeroBuffer {
        &self.buffer
    }

    /// Raw Linux `DMA-BUF` file descriptor (`>= 0`).
    #[must_use]
    pub const fn dmabuf_fd(&self) -> i32 {
        self.dmabuf_fd
    }

    /// Byte size of the external memory allocation.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.buffer.byte_len()
    }
}

// SAFETY: USM pointers are raw memory allocations synchronized by the caller around GPU dispatches.
unsafe impl Send for LevelZeroBuffer {}
// SAFETY: Shared references only expose immutable slices or raw addresses.
unsafe impl Sync for LevelZeroBuffer {}

impl LevelZeroBuffer {
    /// Allocated byte size.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Returns `true` if allocated via `zeMemAllocShared`, `false` if via `zeMemAllocHost`.
    #[must_use]
    pub const fn is_shared(&self) -> bool {
        self.is_shared
    }

    /// Returns `true` when this buffer is directly readable/writable from the host CPU.
    #[must_use]
    pub const fn is_host_accessible(&self) -> bool {
        !self.is_device_only
    }

    /// Raw USM pointer passed as kernel argument.
    #[must_use]
    pub const fn device_ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// Immutable byte view into unified host/shared memory.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        assert!(
            !self.is_device_only,
            "cannot read device-only LevelZeroBuffer directly on CPU"
        );
        // SAFETY: `self.ptr` is valid for `self.byte_len` bytes for the lifetime of `self`.
        unsafe { slice::from_raw_parts(self.ptr.cast::<u8>(), self.byte_len) }
    }

    /// Zero-copy immutable `f32` view into unified host/shared memory (USM allocations are
    /// guaranteed at least 64-byte aligned).
    #[must_use]
    pub fn as_f32_slice(&self) -> &[f32] {
        assert!(
            !self.is_device_only,
            "cannot read device-only LevelZeroBuffer directly on CPU"
        );
        debug_assert_eq!((self.ptr as usize) % align_of::<f32>(), 0);
        // SAFETY: USM allocations are >=64-byte aligned and valid for `self.byte_len / 4` f32s.
        unsafe { slice::from_raw_parts(self.ptr.cast::<f32>(), self.byte_len / 4) }
    }

    /// Zero-copy immutable `u32` view into unified host/shared memory.
    #[must_use]
    pub fn as_u32_slice(&self) -> &[u32] {
        assert!(
            !self.is_device_only,
            "cannot read device-only LevelZeroBuffer directly on CPU"
        );
        debug_assert_eq!((self.ptr as usize) % align_of::<u32>(), 0);
        // SAFETY: USM allocations are >=64-byte aligned and valid for `self.byte_len / 4` u32s.
        unsafe { slice::from_raw_parts(self.ptr.cast::<u32>(), self.byte_len / 4) }
    }

    /// Mutable byte view into unified host/shared memory.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        assert!(
            !self.is_device_only,
            "cannot write device-only LevelZeroBuffer directly on CPU"
        );
        // SAFETY: `self.ptr` is exclusively borrowed and valid for `self.byte_len` bytes.
        unsafe { slice::from_raw_parts_mut(self.ptr.cast::<u8>(), self.byte_len) }
    }

    /// Writes raw bytes starting at offset 0.
    pub fn write_bytes(&mut self, data: &[u8]) -> anyhow::Result<()> {
        ensure!(
            data.len() <= self.byte_len,
            "write_bytes overflow: {} > {}",
            data.len(),
            self.byte_len
        );
        self.as_mut_slice()[..data.len()].copy_from_slice(data);
        Ok(())
    }

    /// Reads `len` bytes starting at offset 0.
    pub fn read_bytes(&self, len: usize) -> anyhow::Result<Vec<u8>> {
        ensure!(
            len <= self.byte_len,
            "read_bytes overflow: {len} > {}",
            self.byte_len
        );
        Ok(self.as_slice()[..len].to_vec())
    }

    /// Writes `f32` elements starting at offset 0.
    pub fn write_f32(&mut self, data: &[f32]) -> anyhow::Result<()> {
        let bytes = std::mem::size_of_val(data);
        ensure!(
            bytes <= self.byte_len,
            "write_f32 overflow: {bytes} > {}",
            self.byte_len
        );
        // SAFETY: `data` is contiguous `f32` values and `self.ptr` is 64-byte aligned.
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), self.ptr.cast::<u8>(), bytes);
        }
        Ok(())
    }

    /// Reads `count` `f32` elements starting at offset 0.
    pub fn read_f32(&self, count: usize) -> anyhow::Result<Vec<f32>> {
        let bytes = count * std::mem::size_of::<f32>();
        ensure!(
            bytes <= self.byte_len,
            "read_f32 overflow: {bytes} > {}",
            self.byte_len
        );
        let mut out = vec![0.0f32; count];
        // SAFETY: `self.ptr` is valid for `bytes` and `out` is contiguous.
        unsafe {
            ptr::copy_nonoverlapping(self.ptr.cast::<u8>(), out.as_mut_ptr().cast::<u8>(), bytes);
        }
        Ok(out)
    }

    /// Writes `u16` (e.g. IEEE FP16 bit pattern) elements starting at offset 0.
    pub fn write_u16(&mut self, data: &[u16]) -> anyhow::Result<()> {
        let bytes = std::mem::size_of_val(data);
        ensure!(
            bytes <= self.byte_len,
            "write_u16 overflow: {bytes} > {}",
            self.byte_len
        );
        // SAFETY: `data` is contiguous `u16` values and `self.ptr` is 64-byte aligned.
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), self.ptr.cast::<u8>(), bytes);
        }
        Ok(())
    }

    /// Reads `count` `u16` elements starting at offset 0.
    pub fn read_u16(&self, count: usize) -> anyhow::Result<Vec<u16>> {
        let bytes = count * std::mem::size_of::<u16>();
        ensure!(
            bytes <= self.byte_len,
            "read_u16 overflow: {bytes} > {}",
            self.byte_len
        );
        let mut out = vec![0u16; count];
        // SAFETY: `self.ptr` is valid for `bytes` and `out` is contiguous.
        unsafe {
            ptr::copy_nonoverlapping(self.ptr.cast::<u8>(), out.as_mut_ptr().cast::<u8>(), bytes);
        }
        Ok(out)
    }
}

impl Drop for LevelZeroBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated via `zeMemAllocHost` / `zeMemAllocShared` on `self.rt.context`.
            unsafe {
                let _ = (self.rt.fns.ze_mem_free)(self.rt.context, self.ptr);
            }
        }
    }
}

// ============================================================================
// Modules, Kernels & Arguments
// ============================================================================

/// Compiled Level Zero GPU module (`ze_module_handle_t`).
pub struct LevelZeroModule {
    rt: Arc<LevelZeroInner>,
    handle: ZeModuleHandle,
}

// SAFETY: Level Zero module handles are thread-safe for kernel creation.
unsafe impl Send for LevelZeroModule {}
// SAFETY: Level Zero module handles are immutable once created.
unsafe impl Sync for LevelZeroModule {}

impl LevelZeroModule {
    /// Creates a kernel handle for `entry_name` inside this module.
    pub fn create_kernel(
        self: &Arc<Self>,
        entry_name: &str,
    ) -> anyhow::Result<Arc<LevelZeroKernel>> {
        let name_cstr = CString::new(entry_name).context("kernel name contains interior NUL")?;
        let desc = ZeKernelDesc {
            stype: ZE_STRUCTURE_TYPE_KERNEL_DESC,
            p_next: ptr::null(),
            flags: 0,
            p_kernel_name: name_cstr.as_ptr(),
        };
        let mut kernel: ZeKernelHandle = ptr::null_mut();
        // SAFETY: Valid module handle and kernel descriptor.
        ze_check(
            unsafe {
                (self.rt.fns.ze_kernel_create)(self.handle, &raw const desc, &raw mut kernel)
            },
            &format!("zeKernelCreate({entry_name})"),
        )?;
        Ok(Arc::new(LevelZeroKernel {
            _module: Arc::clone(self),
            rt: Arc::clone(&self.rt),
            handle: kernel,
            name: entry_name.to_owned(),
        }))
    }
}

impl Drop for LevelZeroModule {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was created by `zeModuleCreate`.
            unsafe {
                let _ = (self.rt.fns.ze_module_destroy)(self.handle);
            }
        }
    }
}

/// Instantiated Level Zero compute kernel (`ze_kernel_handle_t`).
pub struct LevelZeroKernel {
    _module: Arc<LevelZeroModule>,
    rt: Arc<LevelZeroInner>,
    handle: ZeKernelHandle,
    name: String,
}

// SAFETY: Level Zero kernel handle mutations are serialized by command list builders / immediate lists.
unsafe impl Send for LevelZeroKernel {}
// SAFETY: Shared references are only used under synchronized launch recording.
unsafe impl Sync for LevelZeroKernel {}

impl LevelZeroKernel {
    /// Kernel entry symbol name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
}

impl Drop for LevelZeroKernel {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was created by `zeKernelCreate`.
            unsafe {
                let _ = (self.rt.fns.ze_kernel_destroy)(self.handle);
            }
        }
    }
}

/// Typed argument passed to a Level Zero kernel via `zeKernelSetArgumentValue`.
#[derive(Clone, Copy)]
pub enum LevelZeroArg<'a> {
    /// Unified USM buffer pointer (`global T*`).
    Buffer(&'a LevelZeroBuffer),
    /// Unified USM buffer pointer offset by `byte_offset` bytes inside a static activation arena.
    BufferOffset(&'a LevelZeroBuffer, usize),
    /// 32-bit unsigned scalar (`uint`).
    U32(u32),
    /// 32-bit signed scalar (`int`).
    I32(i32),
    /// 64-bit unsigned scalar (`ulong`).
    U64(u64),
    /// 32-bit float scalar (`float`).
    F32(f32),
}

fn bind_kernel_args_and_group_size(
    fns: &ZeFns,
    kernel: &LevelZeroKernel,
    args: &[LevelZeroArg<'_>],
    group_size: [u32; 3],
) -> anyhow::Result<()> {
    // SAFETY: Setting workgroup size on a valid kernel handle.
    ze_check(
        unsafe {
            (fns.ze_kernel_set_group_size)(
                kernel.handle,
                group_size[0],
                group_size[1],
                group_size[2],
            )
        },
        &format!("zeKernelSetGroupSize({})", kernel.name),
    )?;

    for (idx, arg) in args.iter().enumerate() {
        let arg_index = idx as u32;
        let res = match arg {
            LevelZeroArg::Buffer(buf) => {
                let raw_ptr = buf.device_ptr();
                // SAFETY: Passing address of the USM pointer variable with size `sizeof(void*)`.
                unsafe {
                    (fns.ze_kernel_set_argument_value)(
                        kernel.handle,
                        arg_index,
                        std::mem::size_of::<*mut c_void>(),
                        (&raw const raw_ptr).cast::<c_void>(),
                    )
                }
            }
            LevelZeroArg::BufferOffset(buf, byte_offset) => {
                ensure!(
                    *byte_offset < buf.byte_len(),
                    "BufferOffset {byte_offset} out of bounds for buffer of {} bytes",
                    buf.byte_len()
                );
                // SAFETY: `*byte_offset < buf.byte_len()` ensures interior USM pointer is in bounds.
                let raw_ptr = unsafe {
                    buf.device_ptr()
                        .cast::<u8>()
                        .add(*byte_offset)
                        .cast::<c_void>()
                };
                // SAFETY: Passing address of the USM pointer variable with size `sizeof(void*)`.
                unsafe {
                    (fns.ze_kernel_set_argument_value)(
                        kernel.handle,
                        arg_index,
                        std::mem::size_of::<*mut c_void>(),
                        (&raw const raw_ptr).cast::<c_void>(),
                    )
                }
            }
            LevelZeroArg::U32(v) => {
                // SAFETY: Passing address of `u32` with size 4.
                unsafe {
                    (fns.ze_kernel_set_argument_value)(
                        kernel.handle,
                        arg_index,
                        std::mem::size_of::<u32>(),
                        (&raw const *v).cast::<c_void>(),
                    )
                }
            }
            LevelZeroArg::I32(v) => {
                // SAFETY: Passing address of `i32` with size 4.
                unsafe {
                    (fns.ze_kernel_set_argument_value)(
                        kernel.handle,
                        arg_index,
                        std::mem::size_of::<i32>(),
                        (&raw const *v).cast::<c_void>(),
                    )
                }
            }
            LevelZeroArg::U64(v) => {
                // SAFETY: Passing address of `u64` with size 8.
                unsafe {
                    (fns.ze_kernel_set_argument_value)(
                        kernel.handle,
                        arg_index,
                        std::mem::size_of::<u64>(),
                        (&raw const *v).cast::<c_void>(),
                    )
                }
            }
            LevelZeroArg::F32(v) => {
                // SAFETY: Passing address of `f32` with size 4.
                unsafe {
                    (fns.ze_kernel_set_argument_value)(
                        kernel.handle,
                        arg_index,
                        std::mem::size_of::<f32>(),
                        (&raw const *v).cast::<c_void>(),
                    )
                }
            }
        };
        ze_check(
            res,
            &format!("zeKernelSetArgumentValue({}, arg={arg_index})", kernel.name),
        )?;
    }
    Ok(())
}

// ============================================================================
// Immediate Command List
// ============================================================================

/// Synchronous Level Zero immediate command list (`zeCommandListCreateImmediate`) for direct
/// single-kernel execution without recording/closing a command list.
pub struct LevelZeroImmediateList {
    rt: Arc<LevelZeroInner>,
    handle: ZeCommandListHandle,
}

// SAFETY: Immediate command list is owned mutably during dispatches.
unsafe impl Send for LevelZeroImmediateList {}

impl LevelZeroImmediateList {
    /// Launches `kernel` immediately on the GPU and waits synchronously for completion.
    pub fn dispatch_sync(
        &mut self,
        kernel: &LevelZeroKernel,
        args: &[LevelZeroArg<'_>],
        group_count: [u32; 3],
        group_size: [u32; 3],
    ) -> anyhow::Result<()> {
        bind_kernel_args_and_group_size(&self.rt.fns, kernel, args, group_size)?;
        let gc = ZeGroupCount {
            x: group_count[0],
            y: group_count[1],
            z: group_count[2],
        };
        // SAFETY: Valid synchronous immediate command list, kernel handle, and group count.
        ze_check(
            unsafe {
                (self.rt.fns.ze_command_list_append_launch_kernel)(
                    self.handle,
                    kernel.handle,
                    &raw const gc,
                    ptr::null_mut(),
                    0,
                    ptr::null(),
                )
            },
            &format!("zeCommandListAppendLaunchKernel(immediate:{})", kernel.name),
        )
    }
}

impl Drop for LevelZeroImmediateList {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was created by `zeCommandListCreateImmediate`.
            unsafe {
                let _ = (self.rt.fns.ze_command_list_destroy)(self.handle);
            }
        }
    }
}

// ============================================================================
// Pre-Recorded Reusable Command List Graph
// ============================================================================

/// Builder for recording a multi-kernel Level Zero command list once and replaying it repeatedly.
pub struct LevelZeroGraphBuilder {
    rt: Arc<LevelZeroInner>,
    cmd_list: ZeCommandListHandle,
    kernels: Vec<Arc<LevelZeroKernel>>,
    timestamp_buf: Option<LevelZeroBuffer>,
    timestamp_labels: Vec<String>,
    dispatch_count: usize,
}

impl LevelZeroGraphBuilder {
    /// Appends a named GPU global timestamp mark after a barrier (when timestamps are enabled).
    /// Marks can be queried after [`LevelZeroGraph::replay`] via [`LevelZeroGraph::stage_timings_gpu_ns`].
    pub fn add_timestamp_mark(&mut self, label: &str) -> anyhow::Result<&mut Self> {
        let Some(ref ts_buf) = self.timestamp_buf else {
            return Ok(self);
        };
        let slot = self.timestamp_labels.len() + 1;
        ensure!(
            slot < 63,
            "exceeded maximum 62 intermediate GPU timestamp marks per graph"
        );
        // SAFETY: Valid open command list.
        ze_check(
            unsafe {
                (self.rt.fns.ze_command_list_append_barrier)(
                    self.cmd_list,
                    ptr::null_mut(),
                    0,
                    ptr::null(),
                )
            },
            "zeCommandListAppendBarrier(ts-mark)",
        )?;
        // SAFETY: `ts_buf` holds 64 `u64` slots; `slot < 63`.
        let dst = unsafe { ts_buf.device_ptr().cast::<u64>().add(slot) };
        // SAFETY: Valid open command list and USM host timestamp destination pointer.
        ze_check(
            unsafe {
                (self.rt.fns.ze_command_list_append_write_global_timestamp)(
                    self.cmd_list,
                    dst,
                    ptr::null_mut(),
                    0,
                    ptr::null(),
                )
            },
            "zeCommandListAppendWriteGlobalTimestamp(mark)",
        )?;
        self.timestamp_labels.push(label.to_owned());
        Ok(self)
    }
    /// Appends a kernel launch to the pre-recorded command list.
    ///
    /// Per the Level Zero specification, `zeCommandListAppendLaunchKernel` snapshots the kernel's
    /// bound argument values and workgroup size immediately at append time.
    pub fn add_dispatch(
        &mut self,
        kernel: &Arc<LevelZeroKernel>,
        args: &[LevelZeroArg<'_>],
        group_count: [u32; 3],
        group_size: [u32; 3],
    ) -> anyhow::Result<&mut Self> {
        bind_kernel_args_and_group_size(&self.rt.fns, kernel, args, group_size)?;
        let gc = ZeGroupCount {
            x: group_count[0],
            y: group_count[1],
            z: group_count[2],
        };
        // SAFETY: Valid open command list, kernel handle, and group count.
        ze_check(
            unsafe {
                (self.rt.fns.ze_command_list_append_launch_kernel)(
                    self.cmd_list,
                    kernel.handle,
                    &raw const gc,
                    ptr::null_mut(),
                    0,
                    ptr::null(),
                )
            },
            &format!("zeCommandListAppendLaunchKernel({})", kernel.name),
        )?;
        self.kernels.push(Arc::clone(kernel));
        self.dispatch_count += 1;
        Ok(self)
    }

    /// Appends a global execution + memory barrier (`zeCommandListAppendBarrier`).
    pub fn add_barrier(&mut self) -> anyhow::Result<&mut Self> {
        // SAFETY: Valid open command list.
        ze_check(
            unsafe {
                (self.rt.fns.ze_command_list_append_barrier)(
                    self.cmd_list,
                    ptr::null_mut(),
                    0,
                    ptr::null(),
                )
            },
            "zeCommandListAppendBarrier",
        )?;
        Ok(self)
    }

    /// Closes the command list and returns a reusable [`LevelZeroGraph`].
    pub fn finish(mut self) -> anyhow::Result<LevelZeroGraph> {
        if let Some(ref ts_buf) = self.timestamp_buf {
            // Ensure all prior kernels complete before latching the end timestamp.
            // SAFETY: Valid open command list.
            ze_check(
                unsafe {
                    (self.rt.fns.ze_command_list_append_barrier)(
                        self.cmd_list,
                        ptr::null_mut(),
                        0,
                        ptr::null(),
                    )
                },
                "zeCommandListAppendBarrier(pre-ts-end)",
            )?;
            let end_slot = self.timestamp_labels.len() + 1;
            // SAFETY: `ts_buf` holds 64 `u64` slots; `end_slot <= 63`.
            let ts_end = unsafe { ts_buf.device_ptr().cast::<u64>().add(end_slot) };
            // SAFETY: Valid open command list and USM host timestamp destination pointer.
            ze_check(
                unsafe {
                    (self.rt.fns.ze_command_list_append_write_global_timestamp)(
                        self.cmd_list,
                        ts_end,
                        ptr::null_mut(),
                        0,
                        ptr::null(),
                    )
                },
                "zeCommandListAppendWriteGlobalTimestamp(end)",
            )?;
        }

        // SAFETY: Valid open command list.
        ze_check(
            unsafe { (self.rt.fns.ze_command_list_close)(self.cmd_list) },
            "zeCommandListClose",
        )?;

        let cmd_list = self.cmd_list;
        self.cmd_list = ptr::null_mut();
        Ok(LevelZeroGraph {
            rt: Arc::clone(&self.rt),
            cmd_list,
            _kernels: std::mem::take(&mut self.kernels),
            timestamp_buf: self.timestamp_buf.take(),
            timestamp_labels: std::mem::take(&mut self.timestamp_labels),
            dispatch_count: self.dispatch_count,
        })
    }
}

impl Drop for LevelZeroGraphBuilder {
    fn drop(&mut self) {
        if !self.cmd_list.is_null() {
            // SAFETY: Destroys un-finished command list on early error drop.
            unsafe {
                let _ = (self.rt.fns.ze_command_list_destroy)(self.cmd_list);
            }
        }
    }
}

/// Pre-recorded closed Level Zero command list ready for repeated zero-rebuild GPU replay.
pub struct LevelZeroGraph {
    rt: Arc<LevelZeroInner>,
    cmd_list: ZeCommandListHandle,
    _kernels: Vec<Arc<LevelZeroKernel>>,
    timestamp_buf: Option<LevelZeroBuffer>,
    timestamp_labels: Vec<String>,
    dispatch_count: usize,
}

// SAFETY: `LevelZeroGraph` owns its command list handle exclusively during replay.
unsafe impl Send for LevelZeroGraph {}

impl LevelZeroGraph {
    /// Number of kernel dispatches recorded in this command list.
    #[must_use]
    pub const fn dispatch_count(&self) -> usize {
        self.dispatch_count
    }

    fn delta_ns(&self, t0: u64, t1: u64) -> u64 {
        let bits = self.rt.info.timestamp_valid_bits.clamp(1, 64);
        let mask = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let delta_ticks = (t1 & mask).wrapping_sub(t0 & mask) & mask;
        delta_ticks.saturating_mul(self.rt.info.timer_resolution_ns)
    }

    /// Executes the pre-recorded command list on the compute queue and waits for completion.
    pub fn replay(&mut self) -> anyhow::Result<()> {
        let lists = [self.cmd_list];
        // SAFETY: Valid queue and closed command list handle.
        ze_check(
            unsafe {
                (self.rt.fns.ze_command_queue_execute_command_lists)(
                    self.rt.queue,
                    1,
                    lists.as_ptr(),
                    ptr::null_mut(),
                )
            },
            "zeCommandQueueExecuteCommandLists",
        )?;
        // SAFETY: Synchronizing valid compute queue until completion.
        ze_check(
            unsafe { (self.rt.fns.ze_command_queue_synchronize)(self.rt.queue, u64::MAX) },
            "zeCommandQueueSynchronize",
        )
    }

    /// Executes the pre-recorded command list and returns elapsed GPU hardware timestamp time in
    /// nanoseconds (if timestamps were enabled in [`LevelZeroRuntime::begin_graph`]).
    pub fn replay_timed_gpu_ns(&mut self) -> anyhow::Result<Option<u64>> {
        self.replay()?;
        let Some(ref ts_buf) = self.timestamp_buf else {
            return Ok(None);
        };
        let end_slot = self.timestamp_labels.len() + 1;
        let bytes = ts_buf.as_slice();
        let t0 = u64::from_le_bytes(bytes[0..8].try_into().unwrap_or([0; 8]));
        let t1 = u64::from_le_bytes(
            bytes[end_slot * 8..(end_slot + 1) * 8]
                .try_into()
                .unwrap_or([0; 8]),
        );
        Ok(Some(self.delta_ns(t0, t1)))
    }

    /// Returns per-stage GPU elapsed nanoseconds recorded at the last [`Self::replay`] between
    /// consecutive [`LevelZeroGraphBuilder::add_timestamp_mark`] points (plus `"tail"` to end).
    #[must_use]
    pub fn stage_timings_gpu_ns(&self) -> Vec<(String, u64)> {
        let Some(ref ts_buf) = self.timestamp_buf else {
            return Vec::new();
        };
        if self.timestamp_labels.is_empty() {
            return Vec::new();
        }
        let bytes = ts_buf.as_slice();
        let read_slot = |slot: usize| -> u64 {
            u64::from_le_bytes(bytes[slot * 8..(slot + 1) * 8].try_into().unwrap_or([0; 8]))
        };
        let mut out = Vec::with_capacity(self.timestamp_labels.len() + 1);
        let mut prev = read_slot(0);
        for (idx, label) in self.timestamp_labels.iter().enumerate() {
            let cur = read_slot(idx + 1);
            out.push((label.clone(), self.delta_ns(prev, cur)));
            prev = cur;
        }
        let end = read_slot(self.timestamp_labels.len() + 1);
        out.push(("tail".to_owned(), self.delta_ns(prev, end)));
        out
    }
}

impl Drop for LevelZeroGraph {
    fn drop(&mut self) {
        if !self.cmd_list.is_null() {
            // SAFETY: `self.cmd_list` was created by `zeCommandListCreate`.
            unsafe {
                let _ = (self.rt.fns.ze_command_list_destroy)(self.cmd_list);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_zero_abi_struct_sizes_match_lp64_spec() {
        assert_eq!(std::mem::size_of::<ZeDeviceProperties>(), 368);
        assert_eq!(std::mem::size_of::<ZeGroupCount>(), 12);
        assert_eq!(std::mem::offset_of!(ZeDeviceProperties, vendor_id), 20);
        assert_eq!(
            std::mem::offset_of!(ZeDeviceProperties, timer_resolution),
            80
        );
        assert_eq!(std::mem::offset_of!(ZeDeviceProperties, name), 112);
    }

    #[test]
    fn level_zero_availability_probe_does_not_panic() {
        let available = LevelZeroRuntime::is_available();
        if available {
            let rt = LevelZeroRuntime::new().expect("LevelZeroRuntime::new when available");
            assert_ne!(rt.device_info().device_name, "");
        }
    }

    #[test]
    fn spirv_header_validator_checks_magic_and_alignment() {
        assert!(validate_spirv_header(&[0x03, 0x02, 0x23, 0x07, 0, 0, 0, 0]).is_err());
        let mut ok = vec![0u8; 20];
        ok[0..4].copy_from_slice(&0x0723_0203u32.to_le_bytes());
        assert!(validate_spirv_header(&ok).is_ok());
        ok[0] = 0xff;
        assert!(validate_spirv_header(&ok).is_err());
    }
}
