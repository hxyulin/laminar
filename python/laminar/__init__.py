"""Tier-1 Python SDK for Laminar — symbolic Graph/Tensor tracing, nn blocks,
static reverse-mode autodiff, QLoRA/training compilation, and multi-backend codegen.
"""

from .graph import (
    CompiledPlan,
    CompiledTrainingPlan,
    DType,
    Dim,
    GradCheckReport,
    Graph,
    MemoryTier,
    Tensor,
    TrainConfig,
    compile_model,
    doctor,
    find_laminar_bin,
)
from . import nn
from .nn import (
    GqaAttention,
    Linear,
    LoRALinear,
    LoraConfig,
    RmsNorm,
    SwiGluMlp,
    TransformerBlock,
    TransformerBlockConfig,
)

__all__ = [
    "CompiledPlan",
    "CompiledTrainingPlan",
    "DType",
    "Dim",
    "GradCheckReport",
    "Graph",
    "MemoryTier",
    "Tensor",
    "TrainConfig",
    "compile_model",
    "doctor",
    "find_laminar_bin",
    "nn",
    "GqaAttention",
    "Linear",
    "LoRALinear",
    "LoraConfig",
    "RmsNorm",
    "SwiGluMlp",
    "TransformerBlock",
    "TransformerBlockConfig",
]
