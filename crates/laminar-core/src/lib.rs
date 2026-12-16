//! **Laminar** — standalone Tile-Schedule Kernel DSL, declarative Graph IR, backend-aware
//! fusion passes, static activation arena planner, and self-hosted kernel standard library.
//!
//! Laminar compiles declarative [`dsl::KernelProgram`] specs to CUDA (`sm_89` / `sm_120a`),
//! Apple Metal (MSL), Vulkan (GLSL), and CPU SIMD C++, and lowers Hugging Face `config.json`
//! checkpoints into fused SSA [`graph::ModelGraph`] representations with static activation
//! arena plans.

pub mod checkpoint;
pub mod codegen_rust;
pub mod config;
pub mod cost_model;
pub mod dsl;
pub mod format;
pub mod graph;
pub mod lang;
pub mod nn;
pub mod recipes;
pub mod target;
pub mod tensor;

pub use config::{
    GenericConfig, LoopConfig, ModelArch, ModelConfig, Qwen4Config, Qwen4LayerType,
    Qwen4RopeParameters, TextConfig, TokenIdOrList, TransformerConfig, detect_model_arch,
    detect_model_arch_str,
};
pub use cost_model::{
    AutoScheduleReport, CostContext, CostEstimate, KernelBottleneck, RankedSchedule, WaveMetrics,
    auto_schedule, auto_schedule_with_context, estimate_kernel_cost,
    estimate_kernel_cost_with_context,
};
pub use format::{
    BlockSample, CustomBlockQuant, CustomNumberFormat, Hint4XlBlockQuant, NumberFormat,
    ScaleTransform, TensorFormat,
};
pub use recipes::{
    RecipeEntry, RecipeMatch, RecipeOpKind, RecipeSet, ScheduleOverride, ShapeBucket,
};
pub use target::{CpuSimdKind, DetectedHostReport, TargetSpec};
pub use tensor::{CompiledTrainingPlan, CpuInputsBuilder, GradCheckReport, Graph, Tensor};
