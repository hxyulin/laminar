//! Live Vulkan 1.2/1.3 Compute runtime via dynamic loading (`libvulkan.so.1` / `libMoltenVK.dylib`)
//! with zero external crate dependencies, unified zero-copy `HOST_VISIBLE | HOST_COHERENT`
//! buffers, `glslc` → SPIR-V disk caching (`KernelCache`), `spirv-val` validation, and
//! pre-recorded reusable `VkCommandBuffer` graph replay (`VulkanGraph`).
//!
//! Designed specifically for integrated GPUs like Intel NUC Iris Xe (Mesa ANV) and Apple Silicon
//! MoltenVK where unified memory eliminates CPU↔GPU staging copies and single-submit command
//! buffer replay amortizes driver submission overhead to ~40–80 µs.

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

use crate::{cache::KernelCache, dynlib::DynLib};

// ============================================================================
// Raw Vulkan 1.2/1.3 C ABI Types & Constants (64-bit LP64)
// ============================================================================

type VkResult = i32;
type VkBool32 = u32;
type VkFlags = u32;
type VkDeviceSize = u64;
type VkStructureType = u32;

// Dispatchable handles (pointers on all platforms).
type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
type VkCommandBuffer = *mut c_void;

// Non-dispatchable handles (64-bit integers on LP64).
type VkBuffer = u64;
type VkDeviceMemory = u64;
type VkShaderModule = u64;
type VkDescriptorSetLayout = u64;
type VkPipelineLayout = u64;
type VkPipeline = u64;
type VkDescriptorPool = u64;
type VkDescriptorSet = u64;
type VkCommandPool = u64;
type VkFence = u64;
type VkQueryPool = u64;

const VK_SUCCESS: VkResult = 0;
const VK_TRUE: VkBool32 = 1;

const VK_API_VERSION_1_2: u32 = (1 << 22) | (2 << 12);
const VK_API_VERSION_1_3: u32 = (1 << 22) | (3 << 12);

const VK_STRUCTURE_TYPE_APPLICATION_INFO: VkStructureType = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: VkStructureType = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: VkStructureType = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: VkStructureType = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: VkStructureType = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: VkStructureType = 5;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: VkStructureType = 8;
const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: VkStructureType = 11;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: VkStructureType = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: VkStructureType = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: VkStructureType = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: VkStructureType = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: VkStructureType = 30;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: VkStructureType = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: VkStructureType = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: VkStructureType = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: VkStructureType = 35;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: VkStructureType = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: VkStructureType = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: VkStructureType = 42;
const VK_STRUCTURE_TYPE_MEMORY_BARRIER: VkStructureType = 46;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: VkStructureType = 1_000_059_000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: VkStructureType = 1_000_059_001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: VkStructureType =
    1_000_082_000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: VkStructureType = 1_000_083_000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: VkStructureType = 1_000_094_000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES: VkStructureType =
    1_000_175_000;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO: VkStructureType =
    1_000_225_001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES: VkStructureType =
    1_000_225_002;
const VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT: VkFlags = 0x0000_0002;

const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
const VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: u32 = 3;
const VK_PHYSICAL_DEVICE_TYPE_CPU: u32 = 4;

const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x0000_0002;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x0000_0001;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x0000_0002;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x0000_0004;
const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: VkFlags = 0x0000_0008;

const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x0000_0001;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x0000_0002;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x0000_0020;
const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;

const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;

const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x0000_0002;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x0000_0001;
const VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT: VkFlags = 0x0000_0004;

const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: VkFlags = 0x0000_0001;
const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: VkFlags = 0x0000_2000;
const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;

const VK_QUERY_TYPE_TIMESTAMP: u32 = 2;
const VK_QUERY_RESULT_64_BIT: VkFlags = 0x0000_0001;
const VK_QUERY_RESULT_WAIT_BIT: VkFlags = 0x0000_0002;
const VK_WHOLE_SIZE: VkDeviceSize = u64::MAX;

#[cfg(target_os = "macos")]
const VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR: VkFlags = 0x0000_0001;

#[repr(C)]
struct VkApplicationInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceLimits {
    max_image_dimension_1d: u32,
    max_image_dimension_2d: u32,
    max_image_dimension_3d: u32,
    max_image_dimension_cube: u32,
    max_image_array_layers: u32,
    max_texel_buffer_elements: u32,
    max_uniform_buffer_range: u32,
    max_storage_buffer_range: u32,
    max_push_constants_size: u32,
    max_memory_allocation_count: u32,
    max_sampler_allocation_count: u32,
    buffer_image_granularity: VkDeviceSize,
    sparse_address_space_size: VkDeviceSize,
    max_bound_descriptor_sets: u32,
    max_per_stage_descriptor_samplers: u32,
    max_per_stage_descriptor_uniform_buffers: u32,
    max_per_stage_descriptor_storage_buffers: u32,
    max_per_stage_descriptor_sampled_images: u32,
    max_per_stage_descriptor_storage_images: u32,
    max_per_stage_descriptor_input_attachments: u32,
    max_per_stage_resources: u32,
    max_descriptor_set_samplers: u32,
    max_descriptor_set_uniform_buffers: u32,
    max_descriptor_set_uniform_buffers_dynamic: u32,
    max_descriptor_set_storage_buffers: u32,
    max_descriptor_set_storage_buffers_dynamic: u32,
    max_descriptor_set_sampled_images: u32,
    max_descriptor_set_storage_images: u32,
    max_descriptor_set_input_attachments: u32,
    max_vertex_input_attributes: u32,
    max_vertex_input_bindings: u32,
    max_vertex_input_attribute_offset: u32,
    max_vertex_input_binding_stride: u32,
    max_vertex_output_components: u32,
    max_tessellation_generation_level: u32,
    max_tessellation_patch_size: u32,
    max_tessellation_control_per_vertex_input_components: u32,
    max_tessellation_control_per_vertex_output_components: u32,
    max_tessellation_control_per_patch_output_components: u32,
    max_tessellation_control_total_output_components: u32,
    max_tessellation_evaluation_input_components: u32,
    max_tessellation_evaluation_output_components: u32,
    max_geometry_shader_invocations: u32,
    max_geometry_input_components: u32,
    max_geometry_output_components: u32,
    max_geometry_output_vertices: u32,
    max_geometry_total_output_components: u32,
    max_fragment_input_components: u32,
    max_fragment_output_attachments: u32,
    max_fragment_dual_src_attachments: u32,
    max_fragment_combined_output_resources: u32,
    max_compute_shared_memory_size: u32,
    max_compute_work_group_count: [u32; 3],
    max_compute_work_group_invocations: u32,
    max_compute_work_group_size: [u32; 3],
    sub_pixel_precision_bits: u32,
    sub_texel_precision_bits: u32,
    mipmap_precision_bits: u32,
    max_draw_indexed_index_value: u32,
    max_draw_indirect_count: u32,
    max_sampler_lod_bias: f32,
    max_sampler_anisotropy: f32,
    max_viewports: u32,
    max_viewport_dimensions: [u32; 2],
    viewport_bounds_range: [f32; 2],
    viewport_sub_pixel_bits: u32,
    min_memory_map_alignment: usize,
    min_texel_buffer_offset_alignment: VkDeviceSize,
    min_uniform_buffer_offset_alignment: VkDeviceSize,
    min_storage_buffer_offset_alignment: VkDeviceSize,
    min_texel_offset: i32,
    max_texel_offset: u32,
    min_texel_gather_offset: i32,
    max_texel_gather_offset: u32,
    min_interpolation_offset: f32,
    max_interpolation_offset: f32,
    sub_pixel_interpolation_offset_bits: u32,
    max_framebuffer_width: u32,
    max_framebuffer_height: u32,
    max_framebuffer_layers: u32,
    framebuffer_color_sample_counts: VkFlags,
    framebuffer_depth_sample_counts: VkFlags,
    framebuffer_stencil_sample_counts: VkFlags,
    framebuffer_no_attachments_sample_counts: VkFlags,
    max_color_attachments: u32,
    sampled_image_color_sample_counts: VkFlags,
    sampled_image_integer_sample_counts: VkFlags,
    sampled_image_depth_sample_counts: VkFlags,
    sampled_image_stencil_sample_counts: VkFlags,
    storage_image_sample_counts: VkFlags,
    max_sample_mask_words: u32,
    timestamp_compute_and_graphics: VkBool32,
    timestamp_period: f32,
    max_clip_distances: u32,
    max_cull_distances: u32,
    max_combined_clip_and_cull_distances: u32,
    discrete_queue_priorities: u32,
    point_size_range: [f32; 2],
    line_width_range: [f32; 2],
    point_size_granularity: f32,
    line_width_granularity: f32,
    strict_lines: VkBool32,
    standard_sample_locations: VkBool32,
    optimal_buffer_copy_offset_alignment: VkDeviceSize,
    optimal_buffer_copy_row_pitch_alignment: VkDeviceSize,
    non_coherent_atom_size: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceSparseProperties {
    flags: [VkBool32; 5],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceProperties {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [c_char; 256],
    pipeline_cache_uuid: [u8; 16],
    limits: VkPhysicalDeviceLimits,
    sparse_properties: VkPhysicalDeviceSparseProperties,
}

#[repr(C)]
struct VkPhysicalDeviceProperties2 {
    s_type: VkStructureType,
    p_next: *mut c_void,
    properties: VkPhysicalDeviceProperties,
}

#[repr(C)]
struct VkPhysicalDeviceSubgroupProperties {
    s_type: VkStructureType,
    p_next: *mut c_void,
    subgroup_size: u32,
    supported_stages: VkFlags,
    supported_operations: VkFlags,
    quad_operations_in_all_stages: VkBool32,
}

#[repr(C)]
struct VkPhysicalDeviceFeatures2 {
    s_type: VkStructureType,
    p_next: *mut c_void,
    features: [VkBool32; 55],
}

#[repr(C)]
struct VkPhysicalDevice16BitStorageFeatures {
    s_type: VkStructureType,
    p_next: *mut c_void,
    storage_buffer_16bit_access: VkBool32,
    uniform_and_storage_buffer_16bit_access: VkBool32,
    storage_push_constant_16: VkBool32,
    storage_input_output_16: VkBool32,
}

#[repr(C)]
struct VkPhysicalDeviceShaderFloat16Int8Features {
    s_type: VkStructureType,
    p_next: *mut c_void,
    shader_float16: VkBool32,
    shader_int8: VkBool32,
}

#[repr(C)]
struct VkPhysicalDeviceSubgroupSizeControlFeatures {
    s_type: VkStructureType,
    p_next: *mut c_void,
    subgroup_size_control: VkBool32,
    compute_full_subgroups: VkBool32,
}

#[repr(C)]
struct VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures {
    s_type: VkStructureType,
    p_next: *mut c_void,
    shader_subgroup_extended_types: VkBool32,
}

#[repr(C)]
struct VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    required_subgroup_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkQueueFamilyProperties {
    queue_flags: VkFlags,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryType {
    property_flags: VkFlags,
    heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryHeap {
    size: VkDeviceSize,
    flags: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy)]
#[expect(
    clippy::struct_field_names,
    reason = "matches official Vulkan C ABI VkPhysicalDeviceMemoryProperties field names"
)]
struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const c_void,
}

#[repr(C)]
struct VkBufferCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    size: VkDeviceSize,
    usage: VkFlags,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
struct VkMemoryRequirements {
    size: VkDeviceSize,
    alignment: VkDeviceSize,
    memory_type_bits: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    allocation_size: VkDeviceSize,
    memory_type_index: u32,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: VkFlags,
    p_immutable_samplers: *const c_void,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
struct VkPushConstantRange {
    stage_flags: VkFlags,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    set_layout_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    stage: VkFlags,
    module: VkShaderModule,
    p_name: *const c_char,
    p_specialization_info: *const c_void,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    base_pipeline_handle: VkPipeline,
    base_pipeline_index: i32,
}

#[repr(C)]
struct VkDescriptorPoolSize {
    descriptor_type: u32,
    descriptor_count: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    descriptor_pool: VkDescriptorPool,
    descriptor_set_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
struct VkDescriptorBufferInfo {
    buffer: VkBuffer,
    offset: VkDeviceSize,
    range: VkDeviceSize,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: VkStructureType,
    p_next: *const c_void,
    dst_set: VkDescriptorSet,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const c_void,
    p_buffer_info: *const VkDescriptorBufferInfo,
    p_texel_buffer_view: *const c_void,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    command_pool: VkCommandPool,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    p_inheritance_info: *const c_void,
}

#[repr(C)]
struct VkMemoryBarrier {
    s_type: VkStructureType,
    p_next: *const c_void,
    src_access_mask: VkFlags,
    dst_access_mask: VkFlags,
}

#[repr(C)]
struct VkSubmitInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const u64,
    p_wait_dst_stage_mask: *const VkFlags,
    command_buffer_count: u32,
    p_command_buffers: *const VkCommandBuffer,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const u64,
}

#[repr(C)]
struct VkFenceCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
}

#[repr(C)]
struct VkQueryPoolCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    query_type: u32,
    query_count: u32,
    pipeline_statistics: VkFlags,
}

// Compile-time ABI sanity checks for 64-bit LP64 Vulkan structs.
const _: () = assert!(size_of::<VkPhysicalDeviceLimits>() == 504);
const _: () = assert!(size_of::<VkPhysicalDeviceProperties>() == 824);

// ============================================================================
// Dynamically Loaded Vulkan Function Table
// ============================================================================

struct VulkanApi {
    _lib: DynLib,
    vk_create_instance: unsafe extern "C" fn(
        *const VkInstanceCreateInfo,
        *const c_void,
        *mut VkInstance,
    ) -> VkResult,
    vk_destroy_instance: unsafe extern "C" fn(VkInstance, *const c_void),
    vk_enumerate_physical_devices:
        unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult,
    vk_get_physical_device_properties:
        unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties),
    vk_get_physical_device_properties2:
        Option<unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties2)>,
    vk_get_physical_device_features2:
        Option<unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2)>,
    vk_get_physical_device_queue_family_properties:
        unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties),
    vk_get_physical_device_memory_properties:
        unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties),
    vk_create_device: unsafe extern "C" fn(
        VkPhysicalDevice,
        *const VkDeviceCreateInfo,
        *const c_void,
        *mut VkDevice,
    ) -> VkResult,
    vk_destroy_device: unsafe extern "C" fn(VkDevice, *const c_void),
    vk_get_device_queue: unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue),
    vk_device_wait_idle: unsafe extern "C" fn(VkDevice) -> VkResult,
    vk_create_buffer: unsafe extern "C" fn(
        VkDevice,
        *const VkBufferCreateInfo,
        *const c_void,
        *mut VkBuffer,
    ) -> VkResult,
    vk_destroy_buffer: unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void),
    vk_get_buffer_memory_requirements:
        unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements),
    vk_allocate_memory: unsafe extern "C" fn(
        VkDevice,
        *const VkMemoryAllocateInfo,
        *const c_void,
        *mut VkDeviceMemory,
    ) -> VkResult,
    vk_free_memory: unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void),
    vk_bind_buffer_memory:
        unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult,
    vk_map_memory: unsafe extern "C" fn(
        VkDevice,
        VkDeviceMemory,
        VkDeviceSize,
        VkDeviceSize,
        VkFlags,
        *mut *mut c_void,
    ) -> VkResult,
    vk_unmap_memory: unsafe extern "C" fn(VkDevice, VkDeviceMemory),
    vk_create_shader_module: unsafe extern "C" fn(
        VkDevice,
        *const VkShaderModuleCreateInfo,
        *const c_void,
        *mut VkShaderModule,
    ) -> VkResult,
    vk_destroy_shader_module: unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void),
    vk_create_descriptor_set_layout: unsafe extern "C" fn(
        VkDevice,
        *const VkDescriptorSetLayoutCreateInfo,
        *const c_void,
        *mut VkDescriptorSetLayout,
    ) -> VkResult,
    vk_destroy_descriptor_set_layout:
        unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void),
    vk_create_pipeline_layout: unsafe extern "C" fn(
        VkDevice,
        *const VkPipelineLayoutCreateInfo,
        *const c_void,
        *mut VkPipelineLayout,
    ) -> VkResult,
    vk_destroy_pipeline_layout: unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void),
    vk_create_compute_pipelines: unsafe extern "C" fn(
        VkDevice,
        u64,
        u32,
        *const VkComputePipelineCreateInfo,
        *const c_void,
        *mut VkPipeline,
    ) -> VkResult,
    vk_destroy_pipeline: unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void),
    vk_create_descriptor_pool: unsafe extern "C" fn(
        VkDevice,
        *const VkDescriptorPoolCreateInfo,
        *const c_void,
        *mut VkDescriptorPool,
    ) -> VkResult,
    vk_destroy_descriptor_pool: unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void),
    vk_allocate_descriptor_sets: unsafe extern "C" fn(
        VkDevice,
        *const VkDescriptorSetAllocateInfo,
        *mut VkDescriptorSet,
    ) -> VkResult,
    vk_update_descriptor_sets:
        unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void),
    vk_create_command_pool: unsafe extern "C" fn(
        VkDevice,
        *const VkCommandPoolCreateInfo,
        *const c_void,
        *mut VkCommandPool,
    ) -> VkResult,
    vk_destroy_command_pool: unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void),
    vk_allocate_command_buffers: unsafe extern "C" fn(
        VkDevice,
        *const VkCommandBufferAllocateInfo,
        *mut VkCommandBuffer,
    ) -> VkResult,
    vk_free_command_buffers:
        unsafe extern "C" fn(VkDevice, VkCommandPool, u32, *const VkCommandBuffer),
    vk_begin_command_buffer:
        unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult,
    vk_end_command_buffer: unsafe extern "C" fn(VkCommandBuffer) -> VkResult,
    vk_cmd_bind_pipeline: unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline),
    vk_cmd_bind_descriptor_sets: unsafe extern "C" fn(
        VkCommandBuffer,
        u32,
        VkPipelineLayout,
        u32,
        u32,
        *const VkDescriptorSet,
        u32,
        *const u32,
    ),
    vk_cmd_push_constants:
        unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void),
    vk_cmd_dispatch: unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32),
    vk_cmd_pipeline_barrier: unsafe extern "C" fn(
        VkCommandBuffer,
        VkFlags,
        VkFlags,
        VkFlags,
        u32,
        *const VkMemoryBarrier,
        u32,
        *const c_void,
        u32,
        *const c_void,
    ),
    vk_create_fence: unsafe extern "C" fn(
        VkDevice,
        *const VkFenceCreateInfo,
        *const c_void,
        *mut VkFence,
    ) -> VkResult,
    vk_destroy_fence: unsafe extern "C" fn(VkDevice, VkFence, *const c_void),
    vk_reset_fences: unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> VkResult,
    vk_wait_for_fences:
        unsafe extern "C" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult,
    vk_queue_submit: unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult,
    vk_create_query_pool: unsafe extern "C" fn(
        VkDevice,
        *const VkQueryPoolCreateInfo,
        *const c_void,
        *mut VkQueryPool,
    ) -> VkResult,
    vk_destroy_query_pool: unsafe extern "C" fn(VkDevice, VkQueryPool, *const c_void),
    vk_cmd_reset_query_pool: unsafe extern "C" fn(VkCommandBuffer, VkQueryPool, u32, u32),
    vk_cmd_write_timestamp: unsafe extern "C" fn(VkCommandBuffer, VkFlags, VkQueryPool, u32),
    vk_get_query_pool_results: unsafe extern "C" fn(
        VkDevice,
        VkQueryPool,
        u32,
        u32,
        usize,
        *mut c_void,
        VkDeviceSize,
        VkFlags,
    ) -> VkResult,
}

// SAFETY: Vulkan loader entry points are thread-safe immutable function pointers.
unsafe impl Send for VulkanApi {}
// SAFETY: Vulkan loader entry points are thread-safe immutable function pointers.
unsafe impl Sync for VulkanApi {}

impl VulkanApi {
    #[expect(
        clippy::too_many_lines,
        clippy::missing_transmute_annotations,
        reason = "dynamic Vulkan C API table resolution; target fn-pointer types are declared on struct fields"
    )]
    fn load() -> anyhow::Result<Self> {
        let candidates: &[&str] = if cfg!(target_os = "macos") {
            &[
                "libvulkan.1.dylib",
                "libvulkan.dylib",
                "libMoltenVK.dylib",
                "/opt/homebrew/lib/libvulkan.1.dylib",
                "/opt/homebrew/lib/libMoltenVK.dylib",
                "/usr/local/lib/libvulkan.1.dylib",
                "/usr/local/lib/libMoltenVK.dylib",
            ]
        } else {
            &["libvulkan.so.1", "libvulkan.so"]
        };

        let mut last_err = None;
        let mut loaded = None;
        for name in candidates {
            match DynLib::open(name) {
                Ok(lib) => {
                    loaded = Some(lib);
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }
        let Some(lib) = loaded else {
            bail!(
                "failed to load Vulkan loader ({}): {}",
                candidates.join(", "),
                last_err.map_or_else(|| "unknown error".to_owned(), |e| e.to_string())
            );
        };

        macro_rules! load_sym {
            ($name:literal, $ty:ty) => {{
                let ptr = lib.symbol($name)?;
                // SAFETY: Symbol matches the Vulkan C API signature.
                unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
            }};
        }
        macro_rules! load_opt_sym {
            ($name:literal, $ty:ty) => {{
                lib.symbol($name)
                    .ok()
                    // SAFETY: Optional Vulkan 1.1+ symbol matches the Vulkan C API signature.
                    .map(|ptr| unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) })
            }};
        }

        Ok(Self {
            vk_create_instance: load_sym!("vkCreateInstance", _),
            vk_destroy_instance: load_sym!("vkDestroyInstance", _),
            vk_enumerate_physical_devices: load_sym!("vkEnumeratePhysicalDevices", _),
            vk_get_physical_device_properties: load_sym!("vkGetPhysicalDeviceProperties", _),
            vk_get_physical_device_properties2: load_opt_sym!("vkGetPhysicalDeviceProperties2", _),
            vk_get_physical_device_features2: load_opt_sym!("vkGetPhysicalDeviceFeatures2", _),
            vk_get_physical_device_queue_family_properties: load_sym!(
                "vkGetPhysicalDeviceQueueFamilyProperties",
                _
            ),
            vk_get_physical_device_memory_properties: load_sym!(
                "vkGetPhysicalDeviceMemoryProperties",
                _
            ),
            vk_create_device: load_sym!("vkCreateDevice", _),
            vk_destroy_device: load_sym!("vkDestroyDevice", _),
            vk_get_device_queue: load_sym!("vkGetDeviceQueue", _),
            vk_device_wait_idle: load_sym!("vkDeviceWaitIdle", _),
            vk_create_buffer: load_sym!("vkCreateBuffer", _),
            vk_destroy_buffer: load_sym!("vkDestroyBuffer", _),
            vk_get_buffer_memory_requirements: load_sym!("vkGetBufferMemoryRequirements", _),
            vk_allocate_memory: load_sym!("vkAllocateMemory", _),
            vk_free_memory: load_sym!("vkFreeMemory", _),
            vk_bind_buffer_memory: load_sym!("vkBindBufferMemory", _),
            vk_map_memory: load_sym!("vkMapMemory", _),
            vk_unmap_memory: load_sym!("vkUnmapMemory", _),
            vk_create_shader_module: load_sym!("vkCreateShaderModule", _),
            vk_destroy_shader_module: load_sym!("vkDestroyShaderModule", _),
            vk_create_descriptor_set_layout: load_sym!("vkCreateDescriptorSetLayout", _),
            vk_destroy_descriptor_set_layout: load_sym!("vkDestroyDescriptorSetLayout", _),
            vk_create_pipeline_layout: load_sym!("vkCreatePipelineLayout", _),
            vk_destroy_pipeline_layout: load_sym!("vkDestroyPipelineLayout", _),
            vk_create_compute_pipelines: load_sym!("vkCreateComputePipelines", _),
            vk_destroy_pipeline: load_sym!("vkDestroyPipeline", _),
            vk_create_descriptor_pool: load_sym!("vkCreateDescriptorPool", _),
            vk_destroy_descriptor_pool: load_sym!("vkDestroyDescriptorPool", _),
            vk_allocate_descriptor_sets: load_sym!("vkAllocateDescriptorSets", _),
            vk_update_descriptor_sets: load_sym!("vkUpdateDescriptorSets", _),
            vk_create_command_pool: load_sym!("vkCreateCommandPool", _),
            vk_destroy_command_pool: load_sym!("vkDestroyCommandPool", _),
            vk_allocate_command_buffers: load_sym!("vkAllocateCommandBuffers", _),
            vk_free_command_buffers: load_sym!("vkFreeCommandBuffers", _),
            vk_begin_command_buffer: load_sym!("vkBeginCommandBuffer", _),
            vk_end_command_buffer: load_sym!("vkEndCommandBuffer", _),
            vk_cmd_bind_pipeline: load_sym!("vkCmdBindPipeline", _),
            vk_cmd_bind_descriptor_sets: load_sym!("vkCmdBindDescriptorSets", _),
            vk_cmd_push_constants: load_sym!("vkCmdPushConstants", _),
            vk_cmd_dispatch: load_sym!("vkCmdDispatch", _),
            vk_cmd_pipeline_barrier: load_sym!("vkCmdPipelineBarrier", _),
            vk_create_fence: load_sym!("vkCreateFence", _),
            vk_destroy_fence: load_sym!("vkDestroyFence", _),
            vk_reset_fences: load_sym!("vkResetFences", _),
            vk_wait_for_fences: load_sym!("vkWaitForFences", _),
            vk_queue_submit: load_sym!("vkQueueSubmit", _),
            vk_create_query_pool: load_sym!("vkCreateQueryPool", _),
            vk_destroy_query_pool: load_sym!("vkDestroyQueryPool", _),
            vk_cmd_reset_query_pool: load_sym!("vkCmdResetQueryPool", _),
            vk_cmd_write_timestamp: load_sym!("vkCmdWriteTimestamp", _),
            vk_get_query_pool_results: load_sym!("vkGetQueryPoolResults", _),
            _lib: lib,
        })
    }
}

fn check_vk(res: VkResult, op: &str) -> anyhow::Result<()> {
    if res == VK_SUCCESS {
        Ok(())
    } else {
        bail!("Vulkan error {res} during {op}")
    }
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

struct VulkanContextInner {
    api: VulkanApi,
    instance: VkInstance,
    device: VkDevice,
    queue: VkQueue,
    command_pool: VkCommandPool,
    mem_props: VkPhysicalDeviceMemoryProperties,
    info: VulkanDeviceInfo,
}

// SAFETY: Vulkan device/queue handles are synchronized via fences in this single-queue runtime.
unsafe impl Send for VulkanContextInner {}
// SAFETY: Shared read-only access to immutable Vulkan device handles.
unsafe impl Sync for VulkanContextInner {}

impl Drop for VulkanContextInner {
    fn drop(&mut self) {
        // SAFETY: Context owns all Vulkan handles and waits idle before tearing down.
        unsafe {
            let _ = (self.api.vk_device_wait_idle)(self.device);
            (self.api.vk_destroy_command_pool)(self.device, self.command_pool, ptr::null());
            (self.api.vk_destroy_device)(self.device, ptr::null());
            (self.api.vk_destroy_instance)(self.instance, ptr::null());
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
        let api = VulkanApi::load()?;

        // Create VkInstance.
        let app_name = CString::new("laminar-vulkan")?;
        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: app_name.as_ptr(),
            application_version: 1,
            p_engine_name: app_name.as_ptr(),
            engine_version: 1,
            api_version: VK_API_VERSION_1_3,
        };

        #[cfg(target_os = "macos")]
        let port_ext = CString::new("VK_KHR_portability_enumeration")?;
        #[cfg(target_os = "macos")]
        let exts = [port_ext.as_ptr()];

        let mut inst_ci = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_application_info: &raw const app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
        };

        let mut instance: VkInstance = ptr::null_mut();
        #[cfg(target_os = "macos")]
        {
            inst_ci.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
            inst_ci.enabled_extension_count = 1;
            inst_ci.pp_enabled_extension_names = exts.as_ptr();
        }
        // SAFETY: Valid `VkInstanceCreateInfo`.
        let mut rc =
            unsafe { (api.vk_create_instance)(&raw const inst_ci, ptr::null(), &raw mut instance) };
        if rc != VK_SUCCESS {
            // Fallback to Vulkan 1.2 without portability flag if needed.
            let mut app_12 = app_info;
            app_12.api_version = VK_API_VERSION_1_2;
            inst_ci.p_application_info = &raw const app_12;
            inst_ci.flags = 0;
            inst_ci.enabled_extension_count = 0;
            inst_ci.pp_enabled_extension_names = ptr::null();
            // SAFETY: Valid fallback `VkInstanceCreateInfo`.
            rc = unsafe {
                (api.vk_create_instance)(&raw const inst_ci, ptr::null(), &raw mut instance)
            };
        }
        check_vk(rc, "vkCreateInstance")?;

        // Enumerate physical devices.
        let mut dev_count = 0u32;
        // SAFETY: Valid instance.
        check_vk(
            unsafe {
                (api.vk_enumerate_physical_devices)(instance, &raw mut dev_count, ptr::null_mut())
            },
            "vkEnumeratePhysicalDevices(count)",
        )?;
        if dev_count == 0 {
            // SAFETY: Clean up instance on error.
            unsafe { (api.vk_destroy_instance)(instance, ptr::null()) };
            bail!("no Vulkan physical devices found");
        }
        let mut phys_devs = vec![ptr::null_mut(); dev_count as usize];
        // SAFETY: Valid instance and buffer of length `dev_count`.
        check_vk(
            unsafe {
                (api.vk_enumerate_physical_devices)(
                    instance,
                    &raw mut dev_count,
                    phys_devs.as_mut_ptr(),
                )
            },
            "vkEnumeratePhysicalDevices(list)",
        )?;

        // Pick best compute physical device: prefer integrated/discrete hardware GPU over CPU llvmpipe.
        let mut best: Option<(i32, VkPhysicalDevice, VkPhysicalDeviceProperties, u32)> = None;
        for &pd in &phys_devs {
            // SAFETY: Valid physical device.
            let props = unsafe {
                let mut p = std::mem::zeroed::<VkPhysicalDeviceProperties>();
                (api.vk_get_physical_device_properties)(pd, &raw mut p);
                p
            };
            let mut q_count = 0u32;
            // SAFETY: Valid physical device.
            unsafe {
                (api.vk_get_physical_device_queue_family_properties)(
                    pd,
                    &raw mut q_count,
                    ptr::null_mut(),
                );
            }
            let mut q_props = vec![
                // SAFETY: POD struct.
                unsafe { std::mem::zeroed::<VkQueueFamilyProperties>() };
                q_count as usize
            ];
            // SAFETY: Valid physical device and slice.
            unsafe {
                (api.vk_get_physical_device_queue_family_properties)(
                    pd,
                    &raw mut q_count,
                    q_props.as_mut_ptr(),
                );
            }
            let Some(q_idx) = q_props
                .iter()
                .position(|q| q.queue_count > 0 && (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
            else {
                continue;
            };
            let score = match props.device_type {
                VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 100,
                VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 90,
                VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => 50,
                VK_PHYSICAL_DEVICE_TYPE_CPU => 10,
                _ => 20,
            };
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, pd, props, q_idx as u32));
            }
        }

        let Some((_, phys_dev, props, queue_family)) = best else {
            // SAFETY: Clean up instance.
            unsafe { (api.vk_destroy_instance)(instance, ptr::null()) };
            bail!("no Vulkan physical device with a compute queue family found");
        };

        // Query subgroup properties & FP16 / 16-bit storage features (Vulkan 1.1+ / 1.2).
        let mut subgroup_size = 32u32;
        if let Some(get_props2) = api.vk_get_physical_device_properties2 {
            let mut sub_props = VkPhysicalDeviceSubgroupProperties {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                p_next: ptr::null_mut(),
                subgroup_size: 32,
                supported_stages: 0,
                supported_operations: 0,
                quad_operations_in_all_stages: 0,
            };
            let mut props2 = VkPhysicalDeviceProperties2 {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                p_next: (&raw mut sub_props).cast::<c_void>(),
                properties: props,
            };
            // SAFETY: Valid pNext chain.
            unsafe { get_props2(phys_dev, &raw mut props2) };
            if sub_props.subgroup_size > 0 {
                subgroup_size = sub_props.subgroup_size;
            }
        }

        let mut feat_sg_ext = VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES,
            p_next: ptr::null_mut(),
            shader_subgroup_extended_types: 0,
        };
        let mut feat_sg_ctrl = VkPhysicalDeviceSubgroupSizeControlFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
            p_next: (&raw mut feat_sg_ext).cast::<c_void>(),
            subgroup_size_control: 0,
            compute_full_subgroups: 0,
        };
        let mut feat_16bit = VkPhysicalDevice16BitStorageFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
            p_next: (&raw mut feat_sg_ctrl).cast::<c_void>(),
            storage_buffer_16bit_access: 0,
            uniform_and_storage_buffer_16bit_access: 0,
            storage_push_constant_16: 0,
            storage_input_output_16: 0,
        };
        let mut feat_f16 = VkPhysicalDeviceShaderFloat16Int8Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
            p_next: (&raw mut feat_16bit).cast::<c_void>(),
            shader_float16: 0,
            shader_int8: 0,
        };
        if let Some(get_feats2) = api.vk_get_physical_device_features2 {
            let mut feats2 = VkPhysicalDeviceFeatures2 {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                p_next: (&raw mut feat_f16).cast::<c_void>(),
                features: [0; 55],
            };
            // SAFETY: Valid pNext chain for querying Vulkan 1.2/1.3 features.
            unsafe { get_feats2(phys_dev, &raw mut feats2) };
        }
        let supports_fp16 = feat_f16.shader_float16 == VK_TRUE;
        let supports_16bit_storage = feat_16bit.storage_buffer_16bit_access == VK_TRUE;
        let supports_subgroup_size_control = feat_sg_ctrl.subgroup_size_control == VK_TRUE
            && feat_sg_ctrl.compute_full_subgroups == VK_TRUE
            && props.api_version >= VK_API_VERSION_1_3;

        let supports_sg_ext = feat_sg_ext.shader_subgroup_extended_types == VK_TRUE;

        // Query memory properties to detect unified zero-copy memory.
        // SAFETY: POD struct.
        let mut mem_props = unsafe { std::mem::zeroed::<VkPhysicalDeviceMemoryProperties>() };
        // SAFETY: Valid physical device.
        unsafe {
            (api.vk_get_physical_device_memory_properties)(phys_dev, &raw mut mem_props);
        }
        let unified_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let unified_memory = (0..mem_props.memory_type_count as usize)
            .any(|i| (mem_props.memory_types[i].property_flags & unified_flags) == unified_flags);

        // Create logical VkDevice enabling FP16, 16-bit SSBO storage, subgroup extended types, and Vulkan 1.3 subgroup size control.
        let mut enable_sg_ext = VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES,
            p_next: ptr::null_mut(),
            shader_subgroup_extended_types: VkBool32::from(supports_sg_ext),
        };
        let mut enable_sg_ctrl = VkPhysicalDeviceSubgroupSizeControlFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
            p_next: if supports_sg_ext {
                (&raw mut enable_sg_ext).cast::<c_void>()
            } else {
                ptr::null_mut()
            },
            subgroup_size_control: VkBool32::from(supports_subgroup_size_control),
            compute_full_subgroups: VkBool32::from(supports_subgroup_size_control),
        };
        let mut enable_16bit = VkPhysicalDevice16BitStorageFeatures {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
            p_next: if supports_subgroup_size_control {
                (&raw mut enable_sg_ctrl).cast::<c_void>()
            } else {
                ptr::null_mut()
            },
            storage_buffer_16bit_access: VkBool32::from(supports_16bit_storage),
            uniform_and_storage_buffer_16bit_access: feat_16bit
                .uniform_and_storage_buffer_16bit_access,
            storage_push_constant_16: 0,
            storage_input_output_16: 0,
        };
        let enable_f16 = VkPhysicalDeviceShaderFloat16Int8Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
            p_next: if supports_16bit_storage {
                (&raw mut enable_16bit).cast::<c_void>()
            } else if supports_subgroup_size_control {
                (&raw mut enable_sg_ctrl).cast::<c_void>()
            } else {
                ptr::null_mut()
            },
            shader_float16: VkBool32::from(supports_fp16),
            shader_int8: 0,
        };
        let dev_pnext: *const c_void = if supports_fp16 {
            (&raw const enable_f16).cast::<c_void>()
        } else if supports_16bit_storage {
            (&raw const enable_16bit).cast::<c_void>()
        } else if supports_subgroup_size_control {
            (&raw const enable_sg_ctrl).cast::<c_void>()
        } else {
            ptr::null()
        };

        let priority = 1.0_f32;
        let q_ci = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: queue_family,
            queue_count: 1,
            p_queue_priorities: &raw const priority,
        };
        let dev_ci = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: dev_pnext,
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &raw const q_ci,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
            p_enabled_features: ptr::null(),
        };

        let mut device: VkDevice = ptr::null_mut();
        // SAFETY: Valid `VkDeviceCreateInfo`.
        if let Err(e) = check_vk(
            unsafe {
                (api.vk_create_device)(phys_dev, &raw const dev_ci, ptr::null(), &raw mut device)
            },
            "vkCreateDevice",
        ) {
            // SAFETY: Clean up instance on failure.
            unsafe { (api.vk_destroy_instance)(instance, ptr::null()) };
            return Err(e);
        }

        let mut queue: VkQueue = ptr::null_mut();
        // SAFETY: Valid device and queue family.
        unsafe { (api.vk_get_device_queue)(device, queue_family, 0, &raw mut queue) };

        let pool_ci = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index: queue_family,
        };
        let mut command_pool: VkCommandPool = 0;
        // SAFETY: Valid device and pool info.
        if let Err(e) = check_vk(
            unsafe {
                (api.vk_create_command_pool)(
                    device,
                    &raw const pool_ci,
                    ptr::null(),
                    &raw mut command_pool,
                )
            },
            "vkCreateCommandPool",
        ) {
            // SAFETY: Clean up device & instance on failure.
            unsafe {
                (api.vk_destroy_device)(device, ptr::null());
                (api.vk_destroy_instance)(instance, ptr::null());
            }
            return Err(e);
        }

        // SAFETY: `device_name` is a NUL-terminated ASCII/UTF-8 string from the Vulkan driver.
        let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let device_type = match props.device_type {
            VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => "integrated",
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => "discrete",
            VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => "virtual",
            VK_PHYSICAL_DEVICE_TYPE_CPU => "cpu",
            _ => "other",
        }
        .to_owned();
        let api_version = (
            (props.api_version >> 22) & 0x7F,
            (props.api_version >> 12) & 0x3FF,
            props.api_version & 0xFFF,
        );

        let info = VulkanDeviceInfo {
            device_name,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            device_type,
            api_version,
            max_compute_smem_bytes: props.limits.max_compute_shared_memory_size,
            max_push_constants_size: props.limits.max_push_constants_size,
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
                api,
                instance,
                device,
                queue,
                command_pool,
                mem_props,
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

    /// Allocates a persistently-mapped, zero-copy unified `HOST_VISIBLE | HOST_COHERENT`
    /// storage buffer (preferring `DEVICE_LOCAL | HOST_CACHED` on Iris Xe / MoltenVK).
    pub fn alloc_buffer(&self, byte_len: usize) -> anyhow::Result<VulkanBuffer> {
        let alloc_bytes = byte_len.max(4) as VkDeviceSize;
        let buf_ci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: alloc_bytes,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buffer: VkBuffer = 0;
        // SAFETY: Valid device and buffer create info.
        check_vk(
            unsafe {
                (self.inner.api.vk_create_buffer)(
                    self.inner.device,
                    &raw const buf_ci,
                    ptr::null(),
                    &raw mut buffer,
                )
            },
            "vkCreateBuffer",
        )?;

        let mut reqs = VkMemoryRequirements {
            size: 0,
            alignment: 0,
            memory_type_bits: 0,
        };
        // SAFETY: Valid device and buffer.
        unsafe {
            (self.inner.api.vk_get_buffer_memory_requirements)(
                self.inner.device,
                buffer,
                &raw mut reqs,
            );
        }

        let mem_type_idx = self.find_unified_memory_type(reqs.memory_type_bits)?;
        let alloc_info = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: reqs.size,
            memory_type_index: mem_type_idx,
        };
        let mut memory: VkDeviceMemory = 0;
        // SAFETY: Valid memory allocation info.
        if let Err(e) = check_vk(
            unsafe {
                (self.inner.api.vk_allocate_memory)(
                    self.inner.device,
                    &raw const alloc_info,
                    ptr::null(),
                    &raw mut memory,
                )
            },
            "vkAllocateMemory",
        ) {
            // SAFETY: Clean up buffer on error.
            unsafe { (self.inner.api.vk_destroy_buffer)(self.inner.device, buffer, ptr::null()) };
            return Err(e);
        }

        // SAFETY: Valid buffer and device memory.
        if let Err(e) = check_vk(
            unsafe { (self.inner.api.vk_bind_buffer_memory)(self.inner.device, buffer, memory, 0) },
            "vkBindBufferMemory",
        ) {
            // SAFETY: Clean up on error.
            unsafe {
                (self.inner.api.vk_free_memory)(self.inner.device, memory, ptr::null());
                (self.inner.api.vk_destroy_buffer)(self.inner.device, buffer, ptr::null());
            }
            return Err(e);
        }

        let mut mapped: *mut c_void = ptr::null_mut();
        // SAFETY: Memory type is guaranteed `HOST_VISIBLE | HOST_COHERENT`.
        if let Err(e) = check_vk(
            unsafe {
                (self.inner.api.vk_map_memory)(
                    self.inner.device,
                    memory,
                    0,
                    VK_WHOLE_SIZE,
                    0,
                    &raw mut mapped,
                )
            },
            "vkMapMemory",
        ) {
            // SAFETY: Clean up on error.
            unsafe {
                (self.inner.api.vk_free_memory)(self.inner.device, memory, ptr::null());
                (self.inner.api.vk_destroy_buffer)(self.inner.device, buffer, ptr::null());
            }
            return Err(e);
        }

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
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            // 2. Unified zero-copy (DEVICE_LOCAL + HOST_VISIBLE + HOST_COHERENT)
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            // 3. Fallback host-visible coherent (discrete GPUs / llvmpipe)
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        ];
        for req_flags in preferences {
            for i in 0..self.inner.mem_props.memory_type_count {
                if (type_bits & (1u32 << i)) != 0
                    && (self.inner.mem_props.memory_types[i as usize].property_flags & req_flags)
                        == req_flags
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

        let mod_ci = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: std::mem::size_of_val(spirv),
            p_code: spirv.as_ptr(),
        };
        let mut shader_module: VkShaderModule = 0;
        // SAFETY: Valid SPIR-V slice.
        check_vk(
            unsafe {
                (self.inner.api.vk_create_shader_module)(
                    self.inner.device,
                    &raw const mod_ci,
                    ptr::null(),
                    &raw mut shader_module,
                )
            },
            "vkCreateShaderModule",
        )?;

        let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..num_bindings)
            .map(|binding| VkDescriptorSetLayoutBinding {
                binding,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            })
            .collect();
        let dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: num_bindings,
            p_bindings: bindings.as_ptr(),
        };
        let mut set_layout: VkDescriptorSetLayout = 0;
        // SAFETY: Valid descriptor set layout info.
        if let Err(e) = check_vk(
            unsafe {
                (self.inner.api.vk_create_descriptor_set_layout)(
                    self.inner.device,
                    &raw const dsl_ci,
                    ptr::null(),
                    &raw mut set_layout,
                )
            },
            "vkCreateDescriptorSetLayout",
        ) {
            // SAFETY: Clean up shader module.
            unsafe {
                (self.inner.api.vk_destroy_shader_module)(
                    self.inner.device,
                    shader_module,
                    ptr::null(),
                );
            }
            return Err(e);
        }

        let pc_range = VkPushConstantRange {
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: push_constant_bytes,
        };
        let pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: &raw const set_layout,
            push_constant_range_count: u32::from(push_constant_bytes > 0),
            p_push_constant_ranges: if push_constant_bytes > 0 {
                &raw const pc_range
            } else {
                ptr::null()
            },
        };
        let mut pipeline_layout: VkPipelineLayout = 0;
        // SAFETY: Valid pipeline layout info.
        if let Err(e) = check_vk(
            unsafe {
                (self.inner.api.vk_create_pipeline_layout)(
                    self.inner.device,
                    &raw const pl_ci,
                    ptr::null(),
                    &raw mut pipeline_layout,
                )
            },
            "vkCreatePipelineLayout",
        ) {
            // SAFETY: Clean up on error.
            unsafe {
                (self.inner.api.vk_destroy_descriptor_set_layout)(
                    self.inner.device,
                    set_layout,
                    ptr::null(),
                );
                (self.inner.api.vk_destroy_shader_module)(
                    self.inner.device,
                    shader_module,
                    ptr::null(),
                );
            }
            return Err(e);
        }

        let entry = CString::new("main")?;
        let req_sg = required_subgroup_size
            .filter(|_| self.inner.info.supports_subgroup_size_control)
            .map(|sz| VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
                p_next: ptr::null(),
                required_subgroup_size: sz,
            });
        let (stage_pnext, stage_flags) = match &req_sg {
            Some(info) => (
                (&raw const *info).cast::<c_void>(),
                VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
            ),
            None => (ptr::null(), 0),
        };
        let cp_ci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                p_next: stage_pnext,
                flags: stage_flags,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader_module,
                p_name: entry.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: pipeline_layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipeline: VkPipeline = 0;
        // SAFETY: Valid compute pipeline create info.
        let res = unsafe {
            (self.inner.api.vk_create_compute_pipelines)(
                self.inner.device,
                0,
                1,
                &raw const cp_ci,
                ptr::null(),
                &raw mut pipeline,
            )
        };
        // Shader module is no longer needed once pipeline is created.
        // SAFETY: Valid shader module handle.
        unsafe {
            (self.inner.api.vk_destroy_shader_module)(
                self.inner.device,
                shader_module,
                ptr::null(),
            );
        }
        if let Err(e) = check_vk(res, "vkCreateComputePipelines") {
            // SAFETY: Clean up on error.
            unsafe {
                (self.inner.api.vk_destroy_pipeline_layout)(
                    self.inner.device,
                    pipeline_layout,
                    ptr::null(),
                );
                (self.inner.api.vk_destroy_descriptor_set_layout)(
                    self.inner.device,
                    set_layout,
                    ptr::null(),
                );
            }
            return Err(e);
        }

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
        let mut builder = self.begin_graph(false)?;
        builder.add_dispatch(pipeline, buffers, push_constants, workgroups, false)?;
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
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    mapped: *mut u8,
    byte_len: usize,
}

// SAFETY: Host-coherent persistently mapped Vulkan memory may be moved between threads.
unsafe impl Send for VulkanBuffer {}

impl VulkanBuffer {
    /// Buffer length in bytes.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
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
            (self.ctx.api.vk_unmap_memory)(self.ctx.device, self.memory);
            (self.ctx.api.vk_destroy_buffer)(self.ctx.device, self.buffer, ptr::null());
            (self.ctx.api.vk_free_memory)(self.ctx.device, self.memory, ptr::null());
        }
    }
}

/// Compiled Vulkan compute pipeline and its descriptor/push-constant layouts.
pub struct VulkanPipeline {
    ctx: Arc<VulkanContextInner>,
    set_layout: VkDescriptorSetLayout,
    pipeline_layout: VkPipelineLayout,
    pipeline: VkPipeline,
    num_bindings: u32,
    push_constant_bytes: u32,
}

impl Drop for VulkanPipeline {
    fn drop(&mut self) {
        // SAFETY: Pipeline owns its Vulkan pipeline, pipeline layout, and descriptor set layout.
        unsafe {
            (self.ctx.api.vk_destroy_pipeline)(self.ctx.device, self.pipeline, ptr::null());
            (self.ctx.api.vk_destroy_pipeline_layout)(
                self.ctx.device,
                self.pipeline_layout,
                ptr::null(),
            );
            (self.ctx.api.vk_destroy_descriptor_set_layout)(
                self.ctx.device,
                self.set_layout,
                ptr::null(),
            );
        }
    }
}

struct RecordedDispatch {
    set_layout: VkDescriptorSetLayout,
    pipeline_layout: VkPipelineLayout,
    pipeline: VkPipeline,
    buffers: Vec<(VkBuffer, VkDeviceSize)>,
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
    /// Appends a compute dispatch to the command buffer.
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
        ensure!(
            buffers.len() == pipeline.num_bindings as usize,
            "pipeline expects {} buffer bindings, got {}",
            pipeline.num_bindings,
            buffers.len()
        );
        ensure!(
            push_constants.len() == pipeline.push_constant_bytes as usize,
            "pipeline expects {} push constant bytes, got {}",
            pipeline.push_constant_bytes,
            push_constants.len()
        );
        self.steps.push(RecordedDispatch {
            set_layout: pipeline.set_layout,
            pipeline_layout: pipeline.pipeline_layout,
            pipeline: pipeline.pipeline,
            buffers: buffers
                .iter()
                .map(|b| (b.buffer, b.byte_len as VkDeviceSize))
                .collect(),
            push_constants: push_constants.to_vec(),
            workgroups,
            barrier_after,
        });
        Ok(self)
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
        let pool_size = VkDescriptorPoolSize {
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: total_descs.max(1),
        };
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: num_sets,
            pool_size_count: 1,
            p_pool_sizes: &raw const pool_size,
        };
        let mut descriptor_pool: VkDescriptorPool = 0;
        // SAFETY: Valid descriptor pool create info.
        check_vk(
            unsafe {
                (self.ctx.api.vk_create_descriptor_pool)(
                    self.ctx.device,
                    &raw const dp_ci,
                    ptr::null(),
                    &raw mut descriptor_pool,
                )
            },
            "vkCreateDescriptorPool",
        )?;

        // 2. Allocate and update one descriptor set per dispatch step.
        let mut desc_sets = Vec::with_capacity(self.steps.len());
        for step in &self.steps {
            let alloc_info = VkDescriptorSetAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: ptr::null(),
                descriptor_pool,
                descriptor_set_count: 1,
                p_set_layouts: &raw const step.set_layout,
            };
            let mut ds: VkDescriptorSet = 0;
            // SAFETY: Valid descriptor set allocate info.
            check_vk(
                unsafe {
                    (self.ctx.api.vk_allocate_descriptor_sets)(
                        self.ctx.device,
                        &raw const alloc_info,
                        &raw mut ds,
                    )
                },
                "vkAllocateDescriptorSets",
            )?;

            let buf_infos: Vec<VkDescriptorBufferInfo> = step
                .buffers
                .iter()
                .map(|&(buffer, range)| VkDescriptorBufferInfo {
                    buffer,
                    offset: 0,
                    range,
                })
                .collect();
            let writes: Vec<VkWriteDescriptorSet> = buf_infos
                .iter()
                .enumerate()
                .map(|(binding, info)| VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: ds,
                    dst_binding: binding as u32,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: ptr::null(),
                    p_buffer_info: info,
                    p_texel_buffer_view: ptr::null(),
                })
                .collect();
            // SAFETY: `buf_infos` stays alive across `vkUpdateDescriptorSets`.
            unsafe {
                (self.ctx.api.vk_update_descriptor_sets)(
                    self.ctx.device,
                    writes.len() as u32,
                    writes.as_ptr(),
                    0,
                    ptr::null(),
                );
            }
            desc_sets.push(ds);
        }

        // 3. Optional GPU timestamp query pool (2 queries: start, end).
        let mut query_pool: VkQueryPool = 0;
        if self.enable_timestamps {
            let qp_ci = VkQueryPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                query_type: VK_QUERY_TYPE_TIMESTAMP,
                query_count: 2,
                pipeline_statistics: 0,
            };
            // SAFETY: Valid query pool create info.
            check_vk(
                unsafe {
                    (self.ctx.api.vk_create_query_pool)(
                        self.ctx.device,
                        &raw const qp_ci,
                        ptr::null(),
                        &raw mut query_pool,
                    )
                },
                "vkCreateQueryPool",
            )?;
        }

        // 4. Allocate & record reusable primary VkCommandBuffer.
        let cb_ai = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool: self.ctx.command_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        let mut cmd_buf: VkCommandBuffer = ptr::null_mut();
        // SAFETY: Valid command buffer allocate info.
        check_vk(
            unsafe {
                (self.ctx.api.vk_allocate_command_buffers)(
                    self.ctx.device,
                    &raw const cb_ai,
                    &raw mut cmd_buf,
                )
            },
            "vkAllocateCommandBuffers",
        )?;

        let begin_info = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: if self.enable_timestamps {
                // Queries reset on each submission; simultaneous reuse is still valid when serialized by fence.
                0
            } else {
                VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT
            },
            p_inheritance_info: ptr::null(),
        };
        // SAFETY: Valid allocated command buffer.
        check_vk(
            unsafe { (self.ctx.api.vk_begin_command_buffer)(cmd_buf, &raw const begin_info) },
            "vkBeginCommandBuffer",
        )?;

        if query_pool != 0 {
            // SAFETY: Valid command buffer and query pool.
            unsafe {
                (self.ctx.api.vk_cmd_reset_query_pool)(cmd_buf, query_pool, 0, 2);
                (self.ctx.api.vk_cmd_write_timestamp)(
                    cmd_buf,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    query_pool,
                    0,
                );
            }
        }

        let barrier = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };

        for (step, &ds) in self.steps.iter().zip(&desc_sets) {
            // SAFETY: Pipeline, descriptor set, and push constants are valid for this step.
            unsafe {
                (self.ctx.api.vk_cmd_bind_pipeline)(
                    cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    step.pipeline,
                );
                (self.ctx.api.vk_cmd_bind_descriptor_sets)(
                    cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    step.pipeline_layout,
                    0,
                    1,
                    &raw const ds,
                    0,
                    ptr::null(),
                );
                if !step.push_constants.is_empty() {
                    (self.ctx.api.vk_cmd_push_constants)(
                        cmd_buf,
                        step.pipeline_layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        step.push_constants.len() as u32,
                        step.push_constants.as_ptr().cast::<c_void>(),
                    );
                }
                (self.ctx.api.vk_cmd_dispatch)(
                    cmd_buf,
                    step.workgroups[0],
                    step.workgroups[1],
                    step.workgroups[2],
                );
                if step.barrier_after {
                    (self.ctx.api.vk_cmd_pipeline_barrier)(
                        cmd_buf,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        1,
                        &raw const barrier,
                        0,
                        ptr::null(),
                        0,
                        ptr::null(),
                    );
                }
            }
        }

        if query_pool != 0 {
            // SAFETY: Valid command buffer and query pool.
            unsafe {
                (self.ctx.api.vk_cmd_write_timestamp)(
                    cmd_buf,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    query_pool,
                    1,
                );
            }
        }

        // SAFETY: Matching `vkBeginCommandBuffer`.
        check_vk(
            unsafe { (self.ctx.api.vk_end_command_buffer)(cmd_buf) },
            "vkEndCommandBuffer",
        )?;

        // 5. Persistent reusable fence.
        let fence_ci = VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
        };
        let mut fence: VkFence = 0;
        // SAFETY: Valid fence create info.
        check_vk(
            unsafe {
                (self.ctx.api.vk_create_fence)(
                    self.ctx.device,
                    &raw const fence_ci,
                    ptr::null(),
                    &raw mut fence,
                )
            },
            "vkCreateFence",
        )?;

        Ok(VulkanGraph {
            ctx: self.ctx,
            descriptor_pool,
            cmd_buf,
            fence,
            query_pool,
            dispatch_count: self.steps.len(),
        })
    }
}

/// Pre-recorded reusable Vulkan compute command buffer supporting single-submit graph replay.
pub struct VulkanGraph {
    ctx: Arc<VulkanContextInner>,
    descriptor_pool: VkDescriptorPool,
    cmd_buf: VkCommandBuffer,
    fence: VkFence,
    query_pool: VkQueryPool,
    dispatch_count: usize,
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
        let submit = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &raw const self.cmd_buf,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        // SAFETY: Fence and recorded command buffer are owned and serialized per replay call.
        unsafe {
            check_vk(
                (self.ctx.api.vk_reset_fences)(self.ctx.device, 1, &raw const self.fence),
                "vkResetFences",
            )?;
            check_vk(
                (self.ctx.api.vk_queue_submit)(self.ctx.queue, 1, &raw const submit, self.fence),
                "vkQueueSubmit",
            )?;
            check_vk(
                (self.ctx.api.vk_wait_for_fences)(
                    self.ctx.device,
                    1,
                    &raw const self.fence,
                    VK_TRUE,
                    u64::MAX,
                ),
                "vkWaitForFences",
            )?;
        }
        Ok(())
    }

    /// Replays the graph and returns hardware GPU execution duration in nanoseconds from
    /// Vulkan timestamp queries (requires `begin_graph(true)`).
    pub fn replay_timed_gpu_ns(&self) -> anyhow::Result<f64> {
        ensure!(
            self.query_pool != 0,
            "VulkanGraph was built with enable_timestamps = false"
        );
        self.replay()?;
        let mut ts = [0u64; 2];
        // SAFETY: `ts` holds 2 `u64` timestamp results.
        check_vk(
            unsafe {
                (self.ctx.api.vk_get_query_pool_results)(
                    self.ctx.device,
                    self.query_pool,
                    0,
                    2,
                    std::mem::size_of_val(&ts),
                    ts.as_mut_ptr().cast::<c_void>(),
                    size_of::<u64>() as VkDeviceSize,
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
                )
            },
            "vkGetQueryPoolResults",
        )?;
        let ticks = ts[1].saturating_sub(ts[0]);
        Ok((ticks as f64) * f64::from(self.ctx.info.timestamp_period_ns))
    }
}

impl Drop for VulkanGraph {
    fn drop(&mut self) {
        // SAFETY: Graph owns its fence, command buffer, query pool, and descriptor pool.
        unsafe {
            let _ = (self.ctx.api.vk_device_wait_idle)(self.ctx.device);
            (self.ctx.api.vk_destroy_fence)(self.ctx.device, self.fence, ptr::null());
            if self.query_pool != 0 {
                (self.ctx.api.vk_destroy_query_pool)(self.ctx.device, self.query_pool, ptr::null());
            }
            (self.ctx.api.vk_free_command_buffers)(
                self.ctx.device,
                self.ctx.command_pool,
                1,
                &raw const self.cmd_buf,
            );
            (self.ctx.api.vk_destroy_descriptor_pool)(
                self.ctx.device,
                self.descriptor_pool,
                ptr::null(),
            );
        }
    }
}

/// Suppresses dead-code warning for the one-time submit flag constant kept for clarity.
const _: u32 = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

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
}
