//! **laminar-vision** — Optional Vision CNN/ONNX compiler, Intel Level Zero runtime,
//! CPU SIMD vision sessions, and Vulkan/Level Zero vision lowering extracted from
//! `laminar-core` and `laminar-runtime`.
//!
//! Generic portable spatial operators (`laminar_conv2d_nchw_f32`, `laminar_dwconv2d_nchw_f32`,
//! `laminar_maxpool2d_nchw_f32`, `laminar_bilinear_resize_add_nchw_f32`,
//! `laminar_softmax2d_spatial_f32`) remain in `laminar-core`'s `stdlib/core/spatial.lam`.

pub mod level_zero;
pub mod vision;
pub mod vision_cpu;
pub mod vision_l0;
pub mod vision_l0_cnn;
pub mod vision_onnx_l0;
pub mod vision_session_cpu;
pub mod vision_session_l0;

pub use level_zero::{
    LevelZeroArg, LevelZeroBuffer, LevelZeroDeviceInfo, LevelZeroExternalMemory,
    LevelZeroExternalMemoryProperties, LevelZeroGraph, LevelZeroGraphBuilder,
    LevelZeroImmediateList, LevelZeroKernel, LevelZeroModule, LevelZeroRuntime,
    compile_opencl_cached, compile_opencl_to_spirv, find_opencl_spirv_compiler,
};
pub use vision::{
    VisionDType, VisionKernelSpec, VisionLayout, emit_vision_vulkan,
    emit_vision_vulkan_with_layout, f16_bits_to_f32, f32_to_f16_bits, fsv16_to_nchw,
    is_winograd_fsv16_eligible, nchw_to_fsv16, nchw_to_nhwc_pad4, nhwc_pad4_to_nchw,
    pack_weights_oihw_to_fsv16, pack_weights_oihw_to_nhwc_v4, pack_weights_oihw_to_oc4,
    pack_weights_oihw_to_winograd_fsv16, reference_bgr_to_nv12_f64,
    reference_bilinear_upsample_add_f64, reference_conv2d_fused_f64,
    reference_dsnt2d_soft_argmax_f64, reference_gap_gmp_mlp_f64,
    reference_warp_projective_crop_f64,
};
pub use vision_cpu::{
    CpuVisionOpKind, LaminarCpuOp, emit_cpu_vision_library, pack_weights_oihw_to_cpu_f32_oc8,
    pack_weights_oihw_to_cpu_vnni_oc16_ic4,
};
pub use vision_l0::{
    emit_l0_bayer_rg8_to_nv12, emit_l0_warp_projective_crop_bayer_rg8, emit_level_zero_vision,
    l0_bayer_rg8_to_nv12_dispatch_dims, l0_warp_projective_crop_bayer_rg8_dispatch_dims,
    level_zero_dispatch_dims, reference_bayer_rg8_to_bgr,
};
pub use vision_l0_cnn::{
    L0Activation, L0ResidualMode, L0VisionSpec, emit_level_zero_cnn, level_zero_cnn_dispatch_dims,
    pack_nchw_i8_to_dp4a_isv64, pack_nchw_u8_to_dp4a_isv64, pack_weights_dw3x3_to_fsv16,
    pack_weights_oihw_to_dp4a_osv16_isv64, pack_weights_oihw_to_osv16_isv16,
    reference_bgr_letterbox_stem_f64, reference_c2psa_attn_pe_f64, reference_conv2d_dp4a_i8_f64,
    reference_conv2d_l0_f64, reference_dwconv3x3_f64, reference_sppf_maxpool5x5_f64,
};
pub use vision_onnx_l0::{
    OnnxGraph, OnnxNode, OnnxTensor, YoloHeadKind, YoloL0Executor, YoloL0GraphStats,
    compile_yolo_onnx_l0, parse_onnx_bytes, parse_onnx_file,
};
pub use vision_session_cpu::{
    CpuVisionIsaInfo, KeypointRefinerCpuConfig, KeypointRefinerCpuSession, KeypointRefinerCpuStats,
    ProposalFpnCpuConfig, ProposalFpnCpuSession, ProposalFpnCpuStats,
};
pub use vision_session_l0::{
    BayerRg8ToNv12L0Session, BgrToNv12L0Session, KeypointHeadKind, KeypointRefinerL0Config,
    KeypointRefinerL0Session, KeypointRefinerL0Stats, KeypointRefinerOutput, Nv12DmabufTarget,
    ProposalFpnL0Config, ProposalFpnL0Session, ProposalFpnL0Stats, ProposalFpnOutput,
    ProposalFpnPrecision, UnifiedVisionL0Config, UnifiedVisionL0Session, UnifiedVisionL0Stats,
    UnifiedVisionOutput,
};
