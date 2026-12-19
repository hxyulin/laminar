//! Live Vulkan 1.2/1.3 Compute runtime via [`ash`] dynamic loading (`libvulkan.so.1` /
//! `libMoltenVK.dylib` / `vulkan-1.dll`), unified zero-copy `HOST_VISIBLE | HOST_COHERENT`
//! buffers, `glslc` → SPIR-V disk caching (`KernelCache`), `spirv-val` validation, and
//! pre-recorded reusable `VkCommandBuffer` graph replay (`VulkanGraph`).
//!
//! Designed specifically for integrated GPUs like Intel NUC Iris Xe (Mesa ANV) and Apple Silicon
//! MoltenVK as well as discrete Vulkan 1.3/1.4 GPUs (NVIDIA / AMD RADV), where unified memory
//! eliminates CPU↔GPU staging copies and single-submit command buffer replay amortizes driver
//! submission overhead to ~40–80 µs.

use std::{
    fmt, fs,
    path::PathBuf,
    process::Command,
    ptr, slice,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use anyhow::{Context as _, bail, ensure};
use ash::vk;
use serde::{Deserialize, Serialize};

use crate::cache::KernelCache;

// ============================================================================
// Dynamic Vulkan Loader Entry Point
// ============================================================================

fn load_vulkan_entry() -> anyhow::Result<ash::Entry> {
    // SAFETY: Dynamically loading the platform Vulkan loader (`libvulkan.so.1`, `libvulkan.dylib`,
    // or `vulkan-1.dll`) via `ash::Entry::load()`.
    let first_err = match unsafe { ash::Entry::load() } {
        Ok(entry) => return Ok(entry),
        Err(e) => e,
    };

    let fallbacks: &[&str] = if cfg!(target_os = "macos") {
        &[
            "libvulkan.1.dylib",
            "libMoltenVK.dylib",
            "/opt/homebrew/lib/libvulkan.1.dylib",
            "/opt/homebrew/lib/libMoltenVK.dylib",
            "/usr/local/lib/libvulkan.1.dylib",
            "/usr/local/lib/libMoltenVK.dylib",
        ]
    } else if cfg!(unix) {
        &["libvulkan.so"]
    } else {
        &[]
    };

    for path in fallbacks {
        // SAFETY: Dynamically loading a fallback platform Vulkan loader / MoltenVK library path.
        if let Ok(entry) = unsafe { ash::Entry::load_from(path) } {
            return Ok(entry);
        }
    }

    bail!("failed to load Vulkan loader: {first_err}")
}

// ============================================================================
// GLSL 4.60 -> SPIR-V Compilation, Disk Cache, & spirv-val Verification
// ============================================================================

/// Discovers `glslc` (shaderc) on `PATH`.
#[must_use]
pub fn find_glslc() -> Option<PathBuf> {
    find_executable(&["glslc", "/usr/bin/glslc", "/opt/homebrew/bin/glslc"])
}

/// Discovers `glslangValidator` on `PATH`.
#[must_use]
pub fn find_glslang_validator() -> Option<PathBuf> {
    find_executable(&[
        "glslangValidator",
        "/usr/bin/glslangValidator",
        "/opt/homebrew/bin/glslangValidator",
    ])
}

/// Discovers `spirv-val` on `PATH`.
#[must_use]
pub fn find_spirv_val() -> Option<PathBuf> {
    find_executable(&[
        "spirv-val",
        "/usr/bin/spirv-val",
        "/opt/homebrew/bin/spirv-val",
    ])
}

fn find_executable(candidates: &[&str]) -> Option<PathBuf> {
    for &bin in candidates {
        let status = Command::new(bin)
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        if status.is_ok_and(|s| s.success()) {
            return Some(PathBuf::from(bin));
        }
    }
    None
}

struct TempWorkDir(PathBuf);

impl TempWorkDir {
    fn new(tag: &str) -> anyhow::Result<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("laminar_vk_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).with_context(|| format!("create temp dir {}", path.display()))?;
        Ok(Self(path))
    }
}

impl Drop for TempWorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Compiles GLSL 4.60 compute shader source to SPIR-V 1.6 (`--target-env=vulkan1.3 -O`) using
/// `glslc` (preferred) or `glslangValidator`.
pub fn compile_glsl_to_spirv(source: &str) -> anyhow::Result<Vec<u32>> {
    let dir = TempWorkDir::new("glsl")?;
    let src_path = dir.0.join("shader.comp");
    let spv_path = dir.0.join("shader.spv");
    fs::write(&src_path, source).context("write temporary GLSL source")?;

    let output = if let Some(glslc) = find_glslc() {
        Command::new(glslc)
            .args(["-fshader-stage=comp", "--target-env=vulkan1.3", "-O", "-o"])
            .arg(&spv_path)
            .arg(&src_path)
            .output()
            .context("invoke glslc")?
    } else if let Some(glslang) = find_glslang_validator() {
        Command::new(glslang)
            .args(["-V", "--target-env", "vulkan1.3", "-S", "comp", "-o"])
            .arg(&spv_path)
            .arg(&src_path)
            .output()
            .context("invoke glslangValidator")?
    } else {
        bail!("neither `glslc` nor `glslangValidator` found on PATH");
    };

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        bail!("GLSL -> SPIR-V compilation failed:\n{stdout}\n{stderr}");
    }

    let bytes = fs::read(&spv_path).context("read compiled SPIR-V binary")?;
    bytes_to_spirv_words(&bytes)
}

/// Compiles GLSL 4.60 source to SPIR-V with persistent on-disk [`KernelCache`].
pub fn compile_glsl_cached(source: &str, cache: Option<&KernelCache>) -> anyhow::Result<Vec<u32>> {
    let cached_path = cache.map(|c| c.artifact_path("vulkan-spirv13", source, "spv"));
    if let (Some(c), Some(path)) = (cache, cached_path.as_ref())
        && let Some(bytes) = c.get_bytes(path)
    {
        return bytes_to_spirv_words(&bytes);
    }
    let words = compile_glsl_to_spirv(source)?;
    if let (Some(c), Some(path)) = (cache, cached_path.as_ref()) {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let _ = c.put_bytes(path, &bytes);
    }
    Ok(words)
}

/// Validates SPIR-V words with `spirv-val --target-env vulkan1.3`.
///
/// Returns `Ok(true)` if validated cleanly, `Ok(false)` if `spirv-val` is not installed, or
/// `Err(...)` if `spirv-val` reports any validation errors.
pub fn validate_spirv(words: &[u32]) -> anyhow::Result<bool> {
    let Some(spirv_val) = find_spirv_val() else {
        return Ok(false);
    };
    let dir = TempWorkDir::new("spvval")?;
    let spv_path = dir.0.join("shader.spv");
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    fs::write(&spv_path, &bytes).context("write temp SPIR-V for validation")?;

    let output = Command::new(spirv_val)
        .args(["--target-env", "vulkan1.3"])
        .arg(&spv_path)
        .output()
        .context("invoke spirv-val")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("spirv-val failed:\n{stderr}");
    }
    Ok(true)
}

fn bytes_to_spirv_words(bytes: &[u8]) -> anyhow::Result<Vec<u32>> {
    ensure!(
        !bytes.is_empty() && bytes.len().is_multiple_of(4),
        "invalid SPIR-V byte length {}",
        bytes.len()
    );
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    ensure!(
        words[0] == 0x0723_0203,
        "invalid SPIR-V magic header: 0x{:08x}",
        words[0]
    );
    Ok(words)
}

// ============================================================================
// Device Info, Runtime Context, Unified Buffers, Pipelines, & Graph Replay
// ============================================================================

const DEFAULT_MIN_STORAGE_BUFFER_OFFSET_ALIGNMENT: u64 = 256;

const fn default_min_storage_buffer_offset_alignment() -> u64 {
    DEFAULT_MIN_STORAGE_BUFFER_OFFSET_ALIGNMENT
}

/// Validates that a sub-buffer slice `(byte_offset, byte_len)` is non-empty and fits within
/// `buffer_byte_len` without integer overflow.
fn validate_buffer_slice_bounds(
    buffer_byte_len: u64,
    byte_offset: u64,
    byte_len: u64,
) -> anyhow::Result<()> {
    ensure!(byte_len > 0, "VulkanBufferSlice byte_len must be > 0");
    let end = byte_offset.checked_add(byte_len).ok_or_else(|| {
        anyhow::anyhow!("VulkanBufferSlice offset ({byte_offset}) + len ({byte_len}) overflows u64")
    })?;
    ensure!(
        end <= buffer_byte_len,
        "VulkanBufferSlice [{byte_offset}..{end}) exceeds buffer byte_len ({buffer_byte_len})"
    );
    Ok(())
}

/// Validates that `byte_offset` satisfies the device's `minStorageBufferOffsetAlignment`.
fn validate_buffer_slice_alignment(
    byte_offset: u64,
    min_storage_buffer_offset_alignment: u64,
) -> anyhow::Result<()> {
    if min_storage_buffer_offset_alignment > 0 {
        ensure!(
            byte_offset.is_multiple_of(min_storage_buffer_offset_alignment),
            "VulkanBufferSlice byte_offset ({byte_offset}) is not aligned to min_storage_buffer_offset_alignment ({min_storage_buffer_offset_alignment})"
        );
    }
    Ok(())
}

/// Hardware properties queried from the active Vulkan compute physical device.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "explicit queried Vulkan device capability flags"
)]
pub struct VulkanDeviceInfo {
    /// Physical device name string (e.g. `"Intel(R) Iris(R) Xe Graphics (RPL-P)"`).
    pub device_name: String,
    /// PCI vendor ID (`0x8086` Intel, `0x1002` AMD, `0x10de` NVIDIA, `0x106b` Apple).
    pub vendor_id: u32,
    /// PCI device ID.
    pub device_id: u32,
    /// Device type label (`"integrated"`, `"discrete"`, `"virtual"`, `"cpu"`, `"other"`).
    pub device_type: String,
    /// Vulkan API version `(major, minor, patch)`.
    pub api_version: (u32, u32, u32),
    /// Maximum compute workgroup shared memory (SLM) in bytes.
    pub max_compute_smem_bytes: u32,
    /// Maximum push constant block size in bytes.
    pub max_push_constants_size: u32,
    /// Minimum required byte alignment for `STORAGE_BUFFER` descriptor offsets (`minStorageBufferOffsetAlignment`).
    #[serde(default = "default_min_storage_buffer_offset_alignment")]
    pub min_storage_buffer_offset_alignment: u64,
    /// Reported hardware subgroup width.
    pub subgroup_size: u32,
    /// True when the device supports native FP16 arithmetic (`shaderFloat16`).
    pub supports_fp16: bool,
    /// True when the device supports 16-bit SSBO storage (`storageBuffer16BitAccess`).
    pub supports_16bit_storage: bool,
    /// True when Vulkan 1.3 `subgroupSizeControl` & `computeFullSubgroups` are enabled (guarantees SIMD16 on Iris Xe).
    pub supports_subgroup_size_control: bool,
    /// True when host-visible coherent memory is also `DEVICE_LOCAL` (true unified zero-copy).
    pub unified_memory: bool,
    /// Nanoseconds per GPU timestamp tick (`timestampPeriod`).
    pub timestamp_period_ns: f32,
    /// Selected compute queue family index.
    pub compute_queue_family: u32,
}

impl Default for VulkanDeviceInfo {
    fn default() -> Self {
        Self {
            device_name: String::new(),
            vendor_id: 0,
            device_id: 0,
            device_type: "other".to_owned(),
            api_version: (1, 3, 0),
            max_compute_smem_bytes: 16_384,
            max_push_constants_size: 128,
            min_storage_buffer_offset_alignment: DEFAULT_MIN_STORAGE_BUFFER_OFFSET_ALIGNMENT,
            subgroup_size: 32,
            supports_fp16: false,
            supports_16bit_storage: false,
            supports_subgroup_size_control: false,
            unified_memory: false,
            timestamp_period_ns: 1.0,
            compute_queue_family: 0,
        }
    }
}

struct VulkanContextInner {
    // Field drop order runs AFTER `Drop::drop`, keeping the loaded Vulkan library alive until
    // `vkDestroyInstance` completes.
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    min_subgroup_size: u32,
    max_subgroup_size: u32,
    required_subgroup_size_compute: bool,
    info: VulkanDeviceInfo,
}

impl Drop for VulkanContextInner {
    fn drop(&mut self) {
        // SAFETY: Context owns all Vulkan handles and waits idle before tearing down in reverse
        // creation order (`command_pool` -> `device` -> `instance`), before `_entry` unloads.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Live Vulkan 1.2/1.3 compute runtime supporting zero-copy unified buffers and pre-recorded
/// reusable command-buffer graph replay.
pub struct VulkanRuntime {
    inner: Arc<VulkanContextInner>,
    cache: Option<KernelCache>,
}

impl VulkanRuntime {
    /// Returns `true` if a Vulkan loader and at least one compute-capable physical device exist.
    #[must_use]
    pub fn is_available() -> bool {
        Self::new().is_ok()
    }

    /// Initializes the Vulkan compute runtime on the preferred hardware GPU (skipping CPU
    /// software devices like `llvmpipe` whenever an integrated or discrete GPU is present).
    #[expect(
        clippy::too_many_lines,
        reason = "Vulkan instance, physical device selection, feature probe, logical device, and command pool initialization"
    )]
    pub fn new() -> anyhow::Result<Self> {
        let entry = load_vulkan_entry()?;

        // Create VkInstance (Vulkan 1.3 with macOS portability enumeration, falling back to 1.2).
        let app_13 = vk::ApplicationInfo::default()
            .application_name(c"laminar-vulkan")
            .application_version(1)
            .engine_name(c"laminar-vulkan")
            .engine_version(1)
            .api_version(vk::API_VERSION_1_3);

        #[cfg(target_os = "macos")]
        let portability_exts = [ash::khr::portability_enumeration::NAME.as_ptr()];

        let inst_ci_13 = {
            let ci = vk::InstanceCreateInfo::default().application_info(&app_13);
            #[cfg(target_os = "macos")]
            let ci = ci
                .flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR)
                .enabled_extension_names(&portability_exts);
            ci
        };

        // SAFETY: Valid `InstanceCreateInfo`; `entry` outlives `instance`.
        let instance = if let Ok(inst) = unsafe { entry.create_instance(&inst_ci_13, None) } {
            inst
        } else {
            let app_12 = app_13.api_version(vk::API_VERSION_1_2);
            let inst_ci_12 = vk::InstanceCreateInfo::default().application_info(&app_12);
            // SAFETY: Valid fallback Vulkan 1.2 `InstanceCreateInfo`.
            unsafe { entry.create_instance(&inst_ci_12, None) }
                .context("vkCreateInstance failed")?
        };

        // Enumerate physical devices.
        // SAFETY: `instance` is valid.
        let phys_devs = match unsafe { instance.enumerate_physical_devices() } {
            Ok(devs) => devs,
            Err(e) => {
                // SAFETY: Clean up instance before returning error.
                unsafe { instance.destroy_instance(None) };
                return Err(e).context("vkEnumeratePhysicalDevices failed");
            }
        };
        if phys_devs.is_empty() {
            // SAFETY: Clean up instance before returning error.
            unsafe { instance.destroy_instance(None) };
            bail!("no Vulkan physical devices found");
        }

        // Pick best compute physical device: prefer discrete/integrated hardware GPU over CPU llvmpipe.
        let mut best: Option<(i32, vk::PhysicalDevice, vk::PhysicalDeviceProperties, u32)> = None;
        for pd in phys_devs {
            // SAFETY: `pd` belongs to `instance`.
            let props = unsafe { instance.get_physical_device_properties(pd) };
            // SAFETY: `pd` belongs to `instance`.
            let q_props = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let Some(q_idx) = q_props
                .iter()
                .position(|q| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            else {
                continue;
            };
            let score = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 100,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 90,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 50,
                vk::PhysicalDeviceType::CPU => 10,
                _ => 20,
            };
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, pd, props, q_idx as u32));
            }
        }

        let Some((_, phys_dev, props, queue_family)) = best else {
            // SAFETY: Clean up instance on error.
            unsafe { instance.destroy_instance(None) };
            bail!("no Vulkan physical device with a compute queue family found");
        };

        // Query subgroup properties & Vulkan 1.2/1.3 features via pNext chains.
        let mut subgroup_size = 32u32;
        let mut min_subgroup_size = 32u32;
        let mut max_subgroup_size = 32u32;
        let mut required_subgroup_size_compute = false;
        let mut feat_f16 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        let mut feat_16bit = vk::PhysicalDevice16BitStorageFeatures::default();
        let mut feat_8bit = vk::PhysicalDevice8BitStorageFeatures::default();
        let mut feat_sg_ctrl = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let mut feat_sg_ext = vk::PhysicalDeviceShaderSubgroupExtendedTypesFeatures::default();
        let mut supports_int16 = false;

        if props.api_version >= vk::API_VERSION_1_1 {
            let mut sub_props = vk::PhysicalDeviceSubgroupProperties::default();
            let mut sg_ctrl_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sub_props);
            if props.api_version >= vk::API_VERSION_1_3 {
                props2 = props2.push_next(&mut sg_ctrl_props);
            }
            // SAFETY: `phys_dev` supports Vulkan 1.1+ and `pNext` chain stays live across call.
            unsafe { instance.get_physical_device_properties2(phys_dev, &mut props2) };
            if sub_props.subgroup_size > 0 {
                subgroup_size = sub_props.subgroup_size;
                min_subgroup_size = sub_props.subgroup_size;
                max_subgroup_size = sub_props.subgroup_size;
            }
            if props.api_version >= vk::API_VERSION_1_3
                && sg_ctrl_props.min_subgroup_size > 0
                && sg_ctrl_props.max_subgroup_size >= sg_ctrl_props.min_subgroup_size
            {
                min_subgroup_size = sg_ctrl_props.min_subgroup_size;
                max_subgroup_size = sg_ctrl_props.max_subgroup_size;
                required_subgroup_size_compute = sg_ctrl_props
                    .required_subgroup_size_stages
                    .contains(vk::ShaderStageFlags::COMPUTE);
            }

            let mut feats2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut feat_f16)
                .push_next(&mut feat_16bit)
                .push_next(&mut feat_8bit)
                .push_next(&mut feat_sg_ctrl)
                .push_next(&mut feat_sg_ext);
            // SAFETY: `phys_dev` supports Vulkan 1.1+ and `pNext` chain stays live across call.
            unsafe { instance.get_physical_device_features2(phys_dev, &mut feats2) };
            supports_int16 = feats2.features.shader_int16 == vk::TRUE;
        }

        let supports_fp16 = feat_f16.shader_float16 == vk::TRUE;
        let supports_int8 = feat_f16.shader_int8 == vk::TRUE;
        let supports_16bit_storage = feat_16bit.storage_buffer16_bit_access == vk::TRUE;
        let supports_8bit_storage = feat_8bit.storage_buffer8_bit_access == vk::TRUE;
        let supports_subgroup_size_control = feat_sg_ctrl.subgroup_size_control == vk::TRUE
            && feat_sg_ctrl.compute_full_subgroups == vk::TRUE
            && props.api_version >= vk::API_VERSION_1_3;
        let supports_sg_ext = feat_sg_ext.shader_subgroup_extended_types == vk::TRUE;

        // Query memory properties to detect unified zero-copy memory.
        // SAFETY: `phys_dev` belongs to `instance`.
        let mem_props = unsafe { instance.get_physical_device_memory_properties(phys_dev) };
        let unified_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        let unified_memory = mem_props.memory_types[..mem_props.memory_type_count as usize]
            .iter()
            .any(|mt| mt.property_flags.contains(unified_flags));

        // Create logical VkDevice enabling supported FP16/Int8/Int16, 8/16-bit SSBO storage,
        // subgroup extended types, and Vulkan 1.3 subgroup size control features.
        let mut enable_sg_ext = vk::PhysicalDeviceShaderSubgroupExtendedTypesFeatures::default()
            .shader_subgroup_extended_types(supports_sg_ext);
        let mut enable_sg_ctrl = vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
            .subgroup_size_control(supports_subgroup_size_control)
            .compute_full_subgroups(supports_subgroup_size_control);
        let mut enable_8bit = vk::PhysicalDevice8BitStorageFeatures::default()
            .storage_buffer8_bit_access(supports_8bit_storage)
            .uniform_and_storage_buffer8_bit_access(
                feat_8bit.uniform_and_storage_buffer8_bit_access == vk::TRUE,
            );
        let mut enable_16bit = vk::PhysicalDevice16BitStorageFeatures::default()
            .storage_buffer16_bit_access(supports_16bit_storage)
            .uniform_and_storage_buffer16_bit_access(
                feat_16bit.uniform_and_storage_buffer16_bit_access == vk::TRUE,
            );
        let mut enable_f16 = vk::PhysicalDeviceShaderFloat16Int8Features::default()
            .shader_float16(supports_fp16)
            .shader_int8(supports_int8);
        let core_feats = vk::PhysicalDeviceFeatures::default().shader_int16(supports_int16);

        let priorities = [1.0_f32];
        let queue_cis = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let mut dev_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_cis)
            .enabled_features(&core_feats);
        if supports_sg_ext {
            dev_ci = dev_ci.push_next(&mut enable_sg_ext);
        }
        if supports_subgroup_size_control {
            dev_ci = dev_ci.push_next(&mut enable_sg_ctrl);
        }
        if supports_8bit_storage {
            dev_ci = dev_ci.push_next(&mut enable_8bit);
        }
        if supports_16bit_storage {
            dev_ci = dev_ci.push_next(&mut enable_16bit);
        }
        if supports_fp16 || supports_int8 {
            dev_ci = dev_ci.push_next(&mut enable_f16);
        }

        // SAFETY: Valid `DeviceCreateInfo` and feature `pNext` chain.
        let device = match unsafe { instance.create_device(phys_dev, &dev_ci, None) } {
            Ok(dev) => dev,
            Err(e) => {
                // SAFETY: Clean up instance on failure.
                unsafe { instance.destroy_instance(None) };
                return Err(e).context("vkCreateDevice failed");
            }
        };

        // SAFETY: Queue family index and queue index 0 were requested in `queue_cis`.
        let queue = unsafe { device.get_device_queue(queue_family, 0) };

        let pool_ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(queue_family);
        // SAFETY: Valid `CommandPoolCreateInfo`.
        let command_pool = match unsafe { device.create_command_pool(&pool_ci, None) } {
            Ok(pool) => pool,
            Err(e) => {
                // SAFETY: Clean up device & instance on failure.
                unsafe {
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                return Err(e).context("vkCreateCommandPool failed");
            }
        };

        let device_name = props.device_name_as_c_str().map_or_else(
            |_| "unknown".to_owned(),
            |s| s.to_string_lossy().into_owned(),
        );
        let device_type = match props.device_type {
            vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
            vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
            vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual",
            vk::PhysicalDeviceType::CPU => "cpu",
            _ => "other",
        }
        .to_owned();
        let api_version = (
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version),
            vk::api_version_patch(props.api_version),
        );

        let info = VulkanDeviceInfo {
            device_name,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            device_type,
            api_version,
            max_compute_smem_bytes: props.limits.max_compute_shared_memory_size,
            max_push_constants_size: props.limits.max_push_constants_size,
            min_storage_buffer_offset_alignment: props.limits.min_storage_buffer_offset_alignment,
            subgroup_size,
            supports_fp16,
            supports_16bit_storage,
            supports_subgroup_size_control,
            unified_memory,
            timestamp_period_ns: props.limits.timestamp_period,
            compute_queue_family: queue_family,
        };

        let cache = KernelCache::default_dir().ok();
        Ok(Self {
            inner: Arc::new(VulkanContextInner {
                _entry: entry,
                instance,
                device,
                queue,
                command_pool,
                mem_props,
                min_subgroup_size,
                max_subgroup_size,
                required_subgroup_size_compute,
                info,
            }),
            cache,
        })
    }

    /// Returns queried hardware properties of the active Vulkan compute device.
    #[must_use]
    pub fn device_info(&self) -> &VulkanDeviceInfo {
        &self.inner.info
    }

    /// Returns `true` if compute shaders on this device can run with subgroup width `size`
    /// (either natively or via Vulkan 1.3 `requiredSubgroupSize`).
    #[must_use]
    pub fn supports_subgroup_size(&self, size: u32) -> bool {
        if size == 0 || !size.is_power_of_two() {
            return false;
        }
        if self.inner.info.supports_subgroup_size_control
            && self.inner.required_subgroup_size_compute
        {
            size >= self.inner.min_subgroup_size && size <= self.inner.max_subgroup_size
        } else {
            size == self.inner.info.subgroup_size
        }
    }

    /// Allocates a persistently-mapped, zero-copy unified `HOST_VISIBLE | HOST_COHERENT`
    /// storage buffer (preferring `DEVICE_LOCAL | HOST_CACHED` on Iris Xe / MoltenVK).
    pub fn alloc_buffer(&self, byte_len: usize) -> anyhow::Result<VulkanBuffer> {
        let alloc_bytes = byte_len.max(4) as vk::DeviceSize;
        let buf_ci = vk::BufferCreateInfo::default()
            .size(alloc_bytes)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: Valid device and buffer create info.
        let buffer = unsafe { self.inner.device.create_buffer(&buf_ci, None) }
            .context("vkCreateBuffer failed")?;

        // SAFETY: Valid device and buffer handle.
        let reqs = unsafe { self.inner.device.get_buffer_memory_requirements(buffer) };
        let mem_type_idx = match self.find_unified_memory_type(reqs.memory_type_bits) {
            Ok(idx) => idx,
            Err(e) => {
                // SAFETY: Clean up buffer on error.
                unsafe { self.inner.device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_type_idx);
        // SAFETY: Valid memory allocation info.
        let memory = match unsafe { self.inner.device.allocate_memory(&alloc_info, None) } {
            Ok(mem) => mem,
            Err(e) => {
                // SAFETY: Clean up buffer on error.
                unsafe { self.inner.device.destroy_buffer(buffer, None) };
                return Err(e).context("vkAllocateMemory failed");
            }
        };

        // SAFETY: Valid buffer and device memory.
        if let Err(e) = unsafe { self.inner.device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: Clean up on error.
            unsafe {
                self.inner.device.free_memory(memory, None);
                self.inner.device.destroy_buffer(buffer, None);
            }
            return Err(e).context("vkBindBufferMemory failed");
        }

        // SAFETY: Memory type is guaranteed `HOST_VISIBLE | HOST_COHERENT`.
        let mapped = match unsafe {
            self.inner
                .device
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        } {
            Ok(ptr) => ptr,
            Err(e) => {
                // SAFETY: Clean up on error.
                unsafe {
                    self.inner.device.free_memory(memory, None);
                    self.inner.device.destroy_buffer(buffer, None);
                }
                return Err(e).context("vkMapMemory failed");
            }
        };

        // Zero-initialize for deterministic padding/tails.
        // SAFETY: `mapped` points to at least `alloc_bytes` writable coherent host memory.
        unsafe {
            ptr::write_bytes(mapped.cast::<u8>(), 0, alloc_bytes as usize);
        }

        Ok(VulkanBuffer {
            ctx: Arc::clone(&self.inner),
            buffer,
            memory,
            mapped: mapped.cast::<u8>(),
            byte_len: alloc_bytes as usize,
        })
    }

    /// Allocates a unified buffer initialized with `data` (`f32` elements).
    pub fn alloc_f32(&self, data: &[f32]) -> anyhow::Result<VulkanBuffer> {
        let mut buf = self.alloc_buffer(std::mem::size_of_val(data))?;
        buf.write_f32(data)?;
        Ok(buf)
    }

    /// Allocates a unified buffer initialized with `data` (`u16` / FP16 bit patterns).
    pub fn alloc_u16(&self, data: &[u16]) -> anyhow::Result<VulkanBuffer> {
        let mut buf = self.alloc_buffer(std::mem::size_of_val(data))?;
        buf.write_u16(data)?;
        Ok(buf)
    }

    /// Allocates a unified buffer initialized with raw bytes `data`.
    pub fn alloc_bytes(&self, data: &[u8]) -> anyhow::Result<VulkanBuffer> {
        // Round up to multiple of 4 bytes so GLSL `uint` word reads never overrun the buffer tail.
        let padded = data.len().next_multiple_of(4).max(4);
        let mut buf = self.alloc_buffer(padded)?;
        buf.as_mut_slice()[..data.len()].copy_from_slice(data);
        Ok(buf)
    }

    fn find_unified_memory_type(&self, type_bits: u32) -> anyhow::Result<u32> {
        let preferences = [
            // 1. Unified zero-copy + CPU-cached (ideal on Iris Xe: memoryTypes[2]!)
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
            // 2. Unified zero-copy (DEVICE_LOCAL + HOST_VISIBLE + HOST_COHERENT)
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            // 3. Fallback host-visible coherent (discrete GPUs / llvmpipe)
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ];
        for req_flags in preferences {
            for i in 0..self.inner.mem_props.memory_type_count {
                if (type_bits & (1u32 << i)) != 0
                    && self.inner.mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(req_flags)
                {
                    return Ok(i);
                }
            }
        }
        bail!(
            "no HOST_VISIBLE | HOST_COHERENT Vulkan memory type found for type_bits=0x{type_bits:x}"
        )
    }

    /// Compiles GLSL 4.60 compute shader source (using on-disk cache) and creates a [`VulkanPipeline`].
    pub fn compile_glsl_pipeline(
        &self,
        glsl_source: &str,
        num_bindings: u32,
        push_constant_bytes: u32,
    ) -> anyhow::Result<VulkanPipeline> {
        let spirv = compile_glsl_cached(glsl_source, self.cache.as_ref())?;
        self.create_pipeline_from_spirv(&spirv, num_bindings, push_constant_bytes)
    }

    /// Creates a compute [`VulkanPipeline`] directly from SPIR-V words.
    pub fn create_pipeline_from_spirv(
        &self,
        spirv: &[u32],
        num_bindings: u32,
        push_constant_bytes: u32,
    ) -> anyhow::Result<VulkanPipeline> {
        self.create_pipeline_from_spirv_with_subgroup(
            spirv,
            num_bindings,
            push_constant_bytes,
            None,
        )
    }

    /// Creates a compute [`VulkanPipeline`] from SPIR-V words with an optional Vulkan 1.3
    /// `requiredSubgroupSize` (e.g. `Some(16)` to force SIMD16 on Intel Iris Xe).
    #[expect(
        clippy::too_many_lines,
        reason = "Vulkan shader module, descriptor set layout, pipeline layout, and compute pipeline creation with cleanup"
    )]
    pub fn create_pipeline_from_spirv_with_subgroup(
        &self,
        spirv: &[u32],
        num_bindings: u32,
        push_constant_bytes: u32,
        required_subgroup_size: Option<u32>,
    ) -> anyhow::Result<VulkanPipeline> {
        ensure!(
            push_constant_bytes <= self.inner.info.max_push_constants_size,
            "push_constant_bytes ({push_constant_bytes}) exceeds device limit ({})",
            self.inner.info.max_push_constants_size
        );

        let mod_ci = vk::ShaderModuleCreateInfo::default().code(spirv);
        // SAFETY: Valid SPIR-V slice.
        let shader_module = unsafe { self.inner.device.create_shader_module(&mod_ci, None) }
            .context("vkCreateShaderModule failed")?;

        let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = (0..num_bindings)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dsl_ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: Valid descriptor set layout info.
        let set_layout = match unsafe {
            self.inner
                .device
                .create_descriptor_set_layout(&dsl_ci, None)
        } {
            Ok(layout) => layout,
            Err(e) => {
                // SAFETY: Clean up shader module on error.
                unsafe { self.inner.device.destroy_shader_module(shader_module, None) };
                return Err(e).context("vkCreateDescriptorSetLayout failed");
            }
        };

        let set_layouts = [set_layout];
        let pc_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_constant_bytes)];
        let mut pl_ci = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        if push_constant_bytes > 0 {
            pl_ci = pl_ci.push_constant_ranges(&pc_ranges);
        }
        // SAFETY: Valid pipeline layout info.
        let pipeline_layout =
            match unsafe { self.inner.device.create_pipeline_layout(&pl_ci, None) } {
                Ok(layout) => layout,
                Err(e) => {
                    // SAFETY: Clean up on error.
                    unsafe {
                        self.inner
                            .device
                            .destroy_descriptor_set_layout(set_layout, None);
                        self.inner.device.destroy_shader_module(shader_module, None);
                    }
                    return Err(e).context("vkCreatePipelineLayout failed");
                }
            };

        let mut req_sg = required_subgroup_size
            .filter(|&sz| {
                self.inner.info.supports_subgroup_size_control
                    && self.inner.required_subgroup_size_compute
                    && self.supports_subgroup_size(sz)
            })
            .map(|sz| {
                vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(sz)
            });
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(c"main");
        if let Some(ref mut sg_info) = req_sg {
            stage = stage
                .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                .push_next(sg_info);
        }
        let cp_ci = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout);

        // SAFETY: Valid compute pipeline create info and `shader_module` stays alive across call.
        let res = unsafe {
            self.inner
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[cp_ci], None)
        };
        // Shader module is no longer needed once pipeline is created.
        // SAFETY: Valid shader module handle.
        unsafe {
            self.inner.device.destroy_shader_module(shader_module, None);
        }

        let pipeline = match res {
            Ok(pipelines) => pipelines[0],
            Err((_, err)) => {
                // SAFETY: Clean up on error.
                unsafe {
                    self.inner
                        .device
                        .destroy_pipeline_layout(pipeline_layout, None);
                    self.inner
                        .device
                        .destroy_descriptor_set_layout(set_layout, None);
                }
                return Err(err).context("vkCreateComputePipelines failed");
            }
        };

        Ok(VulkanPipeline {
            ctx: Arc::clone(&self.inner),
            set_layout,
            pipeline_layout,
            pipeline,
            num_bindings,
            push_constant_bytes,
        })
    }

    /// Executes a single compute dispatch synchronously (convenience helper for parity tests).
    pub fn dispatch_sync(
        &self,
        pipeline: &VulkanPipeline,
        buffers: &[&VulkanBuffer],
        push_constants: &[u8],
        workgroups: [u32; 3],
    ) -> anyhow::Result<()> {
        let slices: Vec<VulkanBufferSlice<'_>> =
            buffers.iter().map(|b| b.as_slice_full()).collect();
        self.dispatch_slices_sync(pipeline, &slices, push_constants, workgroups)
    }

    /// Executes a single compute dispatch synchronously using sub-buffer byte-offset slices.
    pub fn dispatch_slices_sync(
        &self,
        pipeline: &VulkanPipeline,
        slices: &[VulkanBufferSlice<'_>],
        push_constants: &[u8],
        workgroups: [u32; 3],
    ) -> anyhow::Result<()> {
        let mut builder = self.begin_graph(false)?;
        builder.add_dispatch_slices(pipeline, slices, push_constants, workgroups, false)?;
        let graph = builder.build()?;
        graph.replay()
    }

    /// Starts building a pre-recorded reusable [`VulkanGraph`] command buffer.
    ///
    /// When `enable_timestamps` is `true`, records `vkCmdWriteTimestamp` at the start and end
    /// of the command buffer so [`VulkanGraph::replay_timed_gpu_ns`] reports pure GPU execution time.
    pub fn begin_graph(&self, enable_timestamps: bool) -> anyhow::Result<VulkanGraphBuilder> {
        Ok(VulkanGraphBuilder {
            ctx: Arc::clone(&self.inner),
            enable_timestamps,
            steps: Vec::new(),
        })
    }
}

/// Unified zero-copy persistently-mapped Vulkan storage buffer (`HOST_VISIBLE | HOST_COHERENT`).
pub struct VulkanBuffer {
    ctx: Arc<VulkanContextInner>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    byte_len: usize,
}

// SAFETY: Host-coherent persistently mapped Vulkan memory may be moved between threads.
unsafe impl Send for VulkanBuffer {}

/// Borrowed byte-offset sub-range of a [`VulkanBuffer`] for zero-copy arena descriptor binding.
#[derive(Clone, Copy)]
pub struct VulkanBufferSlice<'a> {
    /// Backing storage buffer.
    pub buffer: &'a VulkanBuffer,
    /// Byte offset from the start of `buffer` (must satisfy `minStorageBufferOffsetAlignment`).
    pub byte_offset: u64,
    /// Length of the bound range in bytes (`> 0`).
    pub byte_len: u64,
}

impl fmt::Debug for VulkanBufferSlice<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VulkanBufferSlice")
            .field("byte_offset", &self.byte_offset)
            .field("byte_len", &self.byte_len)
            .field("buffer_byte_len", &self.buffer.byte_len())
            .finish()
    }
}

impl VulkanBuffer {
    /// Buffer length in bytes.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Underlying Vulkan `VkBuffer` handle.
    #[must_use]
    pub const fn raw_buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// Returns a [`VulkanBufferSlice`] spanning the entire buffer (`offset = 0`, `len = byte_len`).
    #[must_use]
    pub const fn as_slice_full(&self) -> VulkanBufferSlice<'_> {
        VulkanBufferSlice {
            buffer: self,
            byte_offset: 0,
            byte_len: self.byte_len as u64,
        }
    }

    /// Returns a bounds-checked [`VulkanBufferSlice`] for `[byte_offset .. byte_offset + byte_len)`.
    pub fn slice(&self, byte_offset: u64, byte_len: u64) -> anyhow::Result<VulkanBufferSlice<'_>> {
        validate_buffer_slice_bounds(self.byte_len as u64, byte_offset, byte_len)?;
        Ok(VulkanBufferSlice {
            buffer: self,
            byte_offset,
            byte_len,
        })
    }

    /// Zero-copy read slice of raw bytes directly in unified memory.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `mapped` is persistently mapped for `byte_len` bytes until Drop.
        unsafe { slice::from_raw_parts(self.mapped, self.byte_len) }
    }

    /// Zero-copy mutable slice of raw bytes directly in unified memory.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` guarantees exclusive access to mapped unified memory.
        unsafe { slice::from_raw_parts_mut(self.mapped, self.byte_len) }
    }

    /// Writes `f32` elements directly into unified memory.
    pub fn write_f32(&mut self, data: &[f32]) -> anyhow::Result<()> {
        let bytes = std::mem::size_of_val(data);
        ensure!(
            bytes <= self.byte_len,
            "write_f32 ({bytes}B) exceeds buffer len ({}B)",
            self.byte_len
        );
        // SAFETY: `data` is contiguous POD `f32` memory of length `bytes`.
        let src = unsafe { slice::from_raw_parts(data.as_ptr().cast::<u8>(), bytes) };
        self.as_mut_slice()[..bytes].copy_from_slice(src);
        Ok(())
    }

    /// Reads `count` `f32` elements directly from unified memory.
    pub fn read_f32(&self, count: usize) -> anyhow::Result<Vec<f32>> {
        let bytes = count * 4;
        ensure!(
            bytes <= self.byte_len,
            "read_f32 ({bytes}B) exceeds buffer len ({}B)",
            self.byte_len
        );
        let mut out = vec![0.0_f32; count];
        // SAFETY: `out` is contiguous POD `f32` memory of length `bytes`.
        let dst = unsafe { slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), bytes) };
        dst.copy_from_slice(&self.as_slice()[..bytes]);
        Ok(out)
    }

    /// Writes `u16` (FP16 bit-pattern) elements directly into unified memory.
    pub fn write_u16(&mut self, data: &[u16]) -> anyhow::Result<()> {
        let bytes = std::mem::size_of_val(data);
        ensure!(
            bytes <= self.byte_len,
            "write_u16 ({bytes}B) exceeds buffer len ({}B)",
            self.byte_len
        );
        // SAFETY: `data` is contiguous POD `u16` memory of length `bytes`.
        let src = unsafe { slice::from_raw_parts(data.as_ptr().cast::<u8>(), bytes) };
        self.as_mut_slice()[..bytes].copy_from_slice(src);
        Ok(())
    }

    /// Reads `count` `u16` (FP16 bit-pattern) elements directly from unified memory.
    pub fn read_u16(&self, count: usize) -> anyhow::Result<Vec<u16>> {
        let bytes = count * 2;
        ensure!(
            bytes <= self.byte_len,
            "read_u16 ({bytes}B) exceeds buffer len ({}B)",
            self.byte_len
        );
        let mut out = vec![0_u16; count];
        // SAFETY: `out` is contiguous POD `u16` memory of length `bytes`.
        let dst = unsafe { slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), bytes) };
        dst.copy_from_slice(&self.as_slice()[..bytes]);
        Ok(out)
    }
}

impl Drop for VulkanBuffer {
    fn drop(&mut self) {
        // SAFETY: Buffer owns its `VkBuffer` and mapped `VkDeviceMemory`.
        unsafe {
            self.ctx.device.unmap_memory(self.memory);
            self.ctx.device.destroy_buffer(self.buffer, None);
            self.ctx.device.free_memory(self.memory, None);
        }
    }
}

/// Compiled Vulkan compute pipeline and its descriptor/push-constant layouts.
pub struct VulkanPipeline {
    ctx: Arc<VulkanContextInner>,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    num_bindings: u32,
    push_constant_bytes: u32,
}

impl Drop for VulkanPipeline {
    fn drop(&mut self) {
        // SAFETY: Pipeline owns its Vulkan pipeline, pipeline layout, and descriptor set layout.
        unsafe {
            self.ctx.device.destroy_pipeline(self.pipeline, None);
            self.ctx
                .device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.ctx
                .device
                .destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

struct RecordedDispatch {
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    buffers: Vec<(vk::Buffer, vk::DeviceSize, vk::DeviceSize)>,
    push_constants: Vec<u8>,
    workgroups: [u32; 3],
    barrier_after: bool,
}

/// Builder for recording a multi-kernel compute graph into a single reusable `VkCommandBuffer`.
pub struct VulkanGraphBuilder {
    ctx: Arc<VulkanContextInner>,
    enable_timestamps: bool,
    steps: Vec<RecordedDispatch>,
}

impl VulkanGraphBuilder {
    /// Appends a compute dispatch binding full [`VulkanBuffer`] ranges to the command buffer.
    ///
    /// Set `barrier_after = true` when subsequent dispatches read outputs written by this step.
    /// Set `barrier_after = false` for independent parallel branches (e.g. FPN lateral + upsample
    /// projections or DSNT + semantic MLP) to allow EU overlap on Intel Iris Xe.
    pub fn add_dispatch(
        &mut self,
        pipeline: &VulkanPipeline,
        buffers: &[&VulkanBuffer],
        push_constants: &[u8],
        workgroups: [u32; 3],
        barrier_after: bool,
    ) -> anyhow::Result<&mut Self> {
        let slices: Vec<VulkanBufferSlice<'_>> =
            buffers.iter().map(|b| b.as_slice_full()).collect();
        self.add_dispatch_slices(pipeline, &slices, push_constants, workgroups, barrier_after)?;
        Ok(self)
    }

    /// Appends a compute dispatch binding sub-buffer [`VulkanBufferSlice`] byte ranges to the
    /// command buffer, validating descriptor count, push-constant size, slice bounds, and device
    /// `minStorageBufferOffsetAlignment`.
    pub fn add_dispatch_slices(
        &mut self,
        pipeline: &VulkanPipeline,
        slices: &[VulkanBufferSlice<'_>],
        push_constants: &[u8],
        workgroups: [u32; 3],
        barrier_after: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            slices.len() == pipeline.num_bindings as usize,
            "pipeline expects {} buffer bindings, got {}",
            pipeline.num_bindings,
            slices.len()
        );
        ensure!(
            push_constants.len() == pipeline.push_constant_bytes as usize,
            "pipeline expects {} push constant bytes, got {}",
            pipeline.push_constant_bytes,
            push_constants.len()
        );
        let min_align = self.ctx.info.min_storage_buffer_offset_alignment;
        let mut bound = Vec::with_capacity(slices.len());
        for (idx, s) in slices.iter().enumerate() {
            validate_buffer_slice_bounds(s.buffer.byte_len() as u64, s.byte_offset, s.byte_len)
                .with_context(|| format!("invalid buffer slice at binding {idx}"))?;
            validate_buffer_slice_alignment(s.byte_offset, min_align)
                .with_context(|| format!("misaligned buffer slice at binding {idx}"))?;
            bound.push((s.buffer.raw_buffer(), s.byte_offset, s.byte_len));
        }
        self.steps.push(RecordedDispatch {
            set_layout: pipeline.set_layout,
            pipeline_layout: pipeline.pipeline_layout,
            pipeline: pipeline.pipeline,
            buffers: bound,
            push_constants: push_constants.to_vec(),
            workgroups,
            barrier_after,
        });
        Ok(())
    }

    /// Finalizes and records the primary reusable `VkCommandBuffer`, descriptor sets, fence,
    /// and optional timestamp query pool.
    ///
    /// Note: all [`VulkanPipeline`] and [`VulkanBuffer`] objects referenced in the graph must
    /// outlive the returned [`VulkanGraph`].
    #[expect(
        clippy::too_many_lines,
        reason = "Vulkan descriptor pool, descriptor updates, command buffer recording, fence, and timestamp query setup"
    )]
    pub fn build(self) -> anyhow::Result<VulkanGraph> {
        ensure!(!self.steps.is_empty(), "cannot build empty VulkanGraph");
        let num_sets = u32::try_from(self.steps.len())?;
        let total_descs: u32 = self
            .steps
            .iter()
            .map(|s| u32::try_from(s.buffers.len()).unwrap_or(0))
            .sum();

        // 1. Descriptor pool sized strictly to this graph.
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(total_descs.max(1))];
        let dp_ci = vk::DescriptorPoolCreateInfo::default()
            .max_sets(num_sets)
            .pool_sizes(&pool_sizes);
        // SAFETY: Valid descriptor pool create info.
        let descriptor_pool = unsafe { self.ctx.device.create_descriptor_pool(&dp_ci, None) }
            .context("vkCreateDescriptorPool failed")?;

        // 2. Allocate and update one descriptor set per dispatch step.
        let mut desc_sets = Vec::with_capacity(self.steps.len());
        for step in &self.steps {
            let layouts = [step.set_layout];
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(descriptor_pool)
                .set_layouts(&layouts);
            // SAFETY: Valid descriptor set allocate info.
            let ds = match unsafe { self.ctx.device.allocate_descriptor_sets(&alloc_info) } {
                Ok(sets) => sets[0],
                Err(e) => {
                    // SAFETY: Clean up descriptor pool on error.
                    unsafe {
                        self.ctx
                            .device
                            .destroy_descriptor_pool(descriptor_pool, None);
                    }
                    return Err(e).context("vkAllocateDescriptorSets failed");
                }
            };

            let buf_infos: Vec<vk::DescriptorBufferInfo> = step
                .buffers
                .iter()
                .map(|&(buffer, offset, range)| {
                    vk::DescriptorBufferInfo::default()
                        .buffer(buffer)
                        .offset(offset)
                        .range(range)
                })
                .collect();
            let writes: Vec<vk::WriteDescriptorSet<'_>> = (0..buf_infos.len())
                .map(|binding| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(ds)
                        .dst_binding(binding as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&buf_infos[binding..=binding])
                })
                .collect();
            // SAFETY: `buf_infos` stays alive across `update_descriptor_sets`.
            unsafe {
                self.ctx.device.update_descriptor_sets(&writes, &[]);
            }
            desc_sets.push(ds);
        }

        // 3. Optional GPU timestamp query pool (2 queries: start, end).
        let query_pool = if self.enable_timestamps {
            let qp_ci = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2);
            // SAFETY: Valid query pool create info.
            match unsafe { self.ctx.device.create_query_pool(&qp_ci, None) } {
                Ok(qp) => Some(qp),
                Err(e) => {
                    // SAFETY: Clean up descriptor pool on error.
                    unsafe {
                        self.ctx
                            .device
                            .destroy_descriptor_pool(descriptor_pool, None);
                    }
                    return Err(e).context("vkCreateQueryPool failed");
                }
            }
        } else {
            None
        };

        // 4. Allocate & record reusable primary VkCommandBuffer.
        let cb_ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.ctx.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: Valid command buffer allocate info.
        let cmd_buf = match unsafe { self.ctx.device.allocate_command_buffers(&cb_ai) } {
            Ok(cbs) => cbs[0],
            Err(e) => {
                // SAFETY: Clean up pool(s) on error.
                unsafe {
                    if let Some(qp) = query_pool {
                        self.ctx.device.destroy_query_pool(qp, None);
                    }
                    self.ctx
                        .device
                        .destroy_descriptor_pool(descriptor_pool, None);
                }
                return Err(e).context("vkAllocateCommandBuffers failed");
            }
        };

        let begin_flags = if self.enable_timestamps {
            // Queries reset on each submission; reuse is serialized by the graph fence.
            vk::CommandBufferUsageFlags::empty()
        } else {
            vk::CommandBufferUsageFlags::SIMULTANEOUS_USE
        };
        let begin_info = vk::CommandBufferBeginInfo::default().flags(begin_flags);
        // SAFETY: Valid allocated command buffer.
        if let Err(e) = unsafe { self.ctx.device.begin_command_buffer(cmd_buf, &begin_info) } {
            // SAFETY: Clean up on error.
            unsafe {
                self.ctx
                    .device
                    .free_command_buffers(self.ctx.command_pool, &[cmd_buf]);
                if let Some(qp) = query_pool {
                    self.ctx.device.destroy_query_pool(qp, None);
                }
                self.ctx
                    .device
                    .destroy_descriptor_pool(descriptor_pool, None);
            }
            return Err(e).context("vkBeginCommandBuffer failed");
        }

        if let Some(qp) = query_pool {
            // SAFETY: Valid command buffer and query pool.
            unsafe {
                self.ctx.device.cmd_reset_query_pool(cmd_buf, qp, 0, 2);
                self.ctx.device.cmd_write_timestamp(
                    cmd_buf,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    qp,
                    0,
                );
            }
        }

        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);

        for (step, &ds) in self.steps.iter().zip(&desc_sets) {
            // SAFETY: Pipeline, descriptor set, and push constants are valid for this step.
            unsafe {
                self.ctx.device.cmd_bind_pipeline(
                    cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    step.pipeline,
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd_buf,
                    vk::PipelineBindPoint::COMPUTE,
                    step.pipeline_layout,
                    0,
                    &[ds],
                    &[],
                );
                if !step.push_constants.is_empty() {
                    self.ctx.device.cmd_push_constants(
                        cmd_buf,
                        step.pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        &step.push_constants,
                    );
                }
                self.ctx.device.cmd_dispatch(
                    cmd_buf,
                    step.workgroups[0],
                    step.workgroups[1],
                    step.workgroups[2],
                );
                if step.barrier_after {
                    self.ctx.device.cmd_pipeline_barrier(
                        cmd_buf,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        slice::from_ref(&barrier),
                        &[],
                        &[],
                    );
                }
            }
        }

        if let Some(qp) = query_pool {
            // SAFETY: Valid command buffer and query pool.
            unsafe {
                self.ctx.device.cmd_write_timestamp(
                    cmd_buf,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    qp,
                    1,
                );
            }
        }

        // SAFETY: Matching `begin_command_buffer`.
        if let Err(e) = unsafe { self.ctx.device.end_command_buffer(cmd_buf) } {
            // SAFETY: Clean up on error.
            unsafe {
                self.ctx
                    .device
                    .free_command_buffers(self.ctx.command_pool, &[cmd_buf]);
                if let Some(qp) = query_pool {
                    self.ctx.device.destroy_query_pool(qp, None);
                }
                self.ctx
                    .device
                    .destroy_descriptor_pool(descriptor_pool, None);
            }
            return Err(e).context("vkEndCommandBuffer failed");
        }

        // 5. Persistent reusable fence.
        let fence_ci = vk::FenceCreateInfo::default();
        // SAFETY: Valid fence create info.
        let fence = match unsafe { self.ctx.device.create_fence(&fence_ci, None) } {
            Ok(f) => f,
            Err(e) => {
                // SAFETY: Clean up on error.
                unsafe {
                    self.ctx
                        .device
                        .free_command_buffers(self.ctx.command_pool, &[cmd_buf]);
                    if let Some(qp) = query_pool {
                        self.ctx.device.destroy_query_pool(qp, None);
                    }
                    self.ctx
                        .device
                        .destroy_descriptor_pool(descriptor_pool, None);
                }
                return Err(e).context("vkCreateFence failed");
            }
        };

        Ok(VulkanGraph {
            ctx: self.ctx,
            descriptor_pool,
            cmd_buf,
            fence,
            query_pool,
            dispatch_count: self.steps.len(),
            in_flight: AtomicBool::new(false),
        })
    }
}

/// Pre-recorded reusable Vulkan compute command buffer supporting single-submit graph replay.
pub struct VulkanGraph {
    ctx: Arc<VulkanContextInner>,
    descriptor_pool: vk::DescriptorPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,
    query_pool: Option<vk::QueryPool>,
    dispatch_count: usize,
    in_flight: AtomicBool,
}

impl VulkanGraph {
    /// Number of compute dispatches recorded in this graph.
    #[must_use]
    pub const fn dispatch_count(&self) -> usize {
        self.dispatch_count
    }

    /// Submits the entire pre-recorded command buffer in a single `vkQueueSubmit` and waits for
    /// completion via its reusable `VkFence`.
    pub fn replay(&self) -> anyhow::Result<()> {
        let submit = vk::SubmitInfo::default().command_buffers(slice::from_ref(&self.cmd_buf));
        // SAFETY: Fence and recorded command buffer are owned and serialized per replay call.
        unsafe {
            self.ctx
                .device
                .reset_fences(&[self.fence])
                .context("vkResetFences failed")?;
            self.ctx
                .device
                .queue_submit(self.ctx.queue, &[submit], self.fence)
                .context("vkQueueSubmit failed")?;
            self.in_flight.store(true, Ordering::Release);
            self.ctx
                .device
                .wait_for_fences(&[self.fence], true, u64::MAX)
                .context("vkWaitForFences failed")?;
            self.in_flight.store(false, Ordering::Release);
        }
        Ok(())
    }

    /// Replays the graph and returns hardware GPU execution duration in nanoseconds from
    /// Vulkan timestamp queries (requires `begin_graph(true)`).
    pub fn replay_timed_gpu_ns(&self) -> anyhow::Result<f64> {
        let Some(qp) = self.query_pool else {
            bail!("VulkanGraph was built with enable_timestamps = false");
        };
        self.replay()?;
        let mut ts = [0u64; 2];
        // SAFETY: `ts` holds 2 `u64` timestamp results.
        unsafe {
            self.ctx.device.get_query_pool_results(
                qp,
                0,
                &mut ts,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .context("vkGetQueryPoolResults failed")?;
        let ticks = ts[1].saturating_sub(ts[0]);
        Ok((ticks as f64) * f64::from(self.ctx.info.timestamp_period_ns))
    }
}

impl Drop for VulkanGraph {
    fn drop(&mut self) {
        // SAFETY: Graph owns its fence, command buffer, query pool, and descriptor pool.
        // Only synchronize if a submission is still marked in-flight (e.g. wait_for_fences failed);
        // normal `replay()` calls already wait on `self.fence` before returning so dropping a
        // completed or never-submitted graph never stalls unrelated GPU work with `device_wait_idle`.
        unsafe {
            if self.in_flight.load(Ordering::Acquire)
                && self
                    .ctx
                    .device
                    .wait_for_fences(&[self.fence], true, u64::MAX)
                    .is_err()
            {
                let _ = self.ctx.device.device_wait_idle();
            }
            self.ctx.device.destroy_fence(self.fence, None);
            if let Some(qp) = self.query_pool {
                self.ctx.device.destroy_query_pool(qp, None);
            }
            self.ctx
                .device
                .free_command_buffers(self.ctx.command_pool, &[self.cmd_buf]);
            self.ctx
                .device
                .destroy_descriptor_pool(self.descriptor_pool, None);
        }
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<VulkanContextInner>();
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spirv_word_parser_rejects_bad_magic() {
        let err = bytes_to_spirv_words(&[0, 1, 2, 3]).expect_err("bad magic must fail");
        assert!(err.to_string().contains("magic"));
    }

    #[test]
    fn availability_probe_does_not_panic() {
        // Should cleanly return true (when Vulkan GPU + loader present) or false (e.g. macOS without MoltenVK).
        let _avail = VulkanRuntime::is_available();
    }

    #[test]
    fn buffer_slice_bounds_validation_checks_zero_oob_and_overflow() {
        // Full range and sub-ranges within bounds succeed.
        validate_buffer_slice_bounds(1024, 0, 1024).expect("full buffer slice valid");
        validate_buffer_slice_bounds(1024, 256, 512).expect("middle slice valid");
        validate_buffer_slice_bounds(1024, 768, 256).expect("tail slice valid");

        // Zero-length slice must be rejected.
        let err = validate_buffer_slice_bounds(1024, 0, 0).expect_err("zero len must fail");
        assert!(err.to_string().contains("byte_len"));

        // Out-of-bounds slice must be rejected.
        let err = validate_buffer_slice_bounds(1024, 768, 257).expect_err("oob must fail");
        assert!(err.to_string().contains("exceeds"));

        // Offset + len u64 overflow must be rejected.
        let err = validate_buffer_slice_bounds(1024, u64::MAX - 8, 16)
            .expect_err("u64 overflow must fail");
        assert!(err.to_string().contains("overflows"));
    }

    #[test]
    fn buffer_slice_alignment_validation_enforces_device_limit() {
        // Aligned offsets pass.
        validate_buffer_slice_alignment(0, 256).expect("0 aligned to 256");
        validate_buffer_slice_alignment(256, 256).expect("256 aligned to 256");
        validate_buffer_slice_alignment(512, 64).expect("512 aligned to 64");

        // Zero alignment (unconstrained) allows any offset.
        validate_buffer_slice_alignment(13, 0).expect("0 alignment skips check");
        validate_buffer_slice_alignment(13, 1).expect("1 alignment allows any offset");

        // Misaligned offsets fail with descriptive error.
        let err = validate_buffer_slice_alignment(128, 256).expect_err("128 not aligned to 256");
        assert!(
            err.to_string()
                .contains("min_storage_buffer_offset_alignment")
        );
        let err = validate_buffer_slice_alignment(4, 16).expect_err("4 not aligned to 16");
        assert!(err.to_string().contains("16"));
    }

    #[test]
    fn vulkan_device_info_defaults_and_serde_backcompat() {
        let info = VulkanDeviceInfo::default();
        assert_eq!(info.api_version, (1, 3, 0));
        assert_eq!(info.max_compute_smem_bytes, 16_384);
        assert_eq!(info.max_push_constants_size, 128);
        assert_eq!(info.min_storage_buffer_offset_alignment, 256);
        assert_eq!(info.subgroup_size, 32);
        assert!(!info.supports_fp16);
        assert!(!info.unified_memory);

        // Round-trip serialization preserves min_storage_buffer_offset_alignment.
        let mut custom = info.clone();
        custom.min_storage_buffer_offset_alignment = 64;
        let json = serde_json::to_string(&custom).expect("serialize VulkanDeviceInfo");
        let parsed: VulkanDeviceInfo =
            serde_json::from_str(&json).expect("deserialize VulkanDeviceInfo");
        assert_eq!(parsed.min_storage_buffer_offset_alignment, 64);

        // Legacy JSON missing `min_storage_buffer_offset_alignment` defaults cleanly to 256.
        let mut obj: serde_json::Value = serde_json::from_str(&json).expect("parse json value");
        obj.as_object_mut()
            .expect("json object")
            .remove("min_storage_buffer_offset_alignment");
        let legacy: VulkanDeviceInfo =
            serde_json::from_value(obj).expect("deserialize legacy VulkanDeviceInfo");
        assert_eq!(legacy.min_storage_buffer_offset_alignment, 256);
    }
}
