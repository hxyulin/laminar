//! Live Apple Silicon Metal 3.1+ & Metal 4 (`mpp::tensor_ops::matmul2d`) FP64 oracle parity
//! tests for the Dense BF16, FP8-B128, Strided BMM, INT4-G128 MoE, Hy4.1 ops, and ReLU² sparse
//! fast paths.

#![cfg(target_os = "macos")]

#[path = "metal4_dense_moe/common.rs"]
mod common;
#[path = "metal4_dense_moe/decode_fusion_tests.rs"]
mod decode_fusion_tests;
#[path = "metal4_dense_moe/decode_prefill_fast_tests.rs"]
mod decode_prefill_fast_tests;
#[path = "metal4_dense_moe/dense_tests.rs"]
mod dense_tests;
#[path = "metal4_dense_moe/hy41_tests.rs"]
mod hy41_tests;
#[path = "metal4_dense_moe/mla_fast_tests.rs"]
mod mla_fast_tests;
#[path = "metal4_dense_moe/moe_hy41_fast_tests.rs"]
mod moe_hy41_fast_tests;
#[path = "metal4_dense_moe/nvfp4_fast_tests.rs"]
mod nvfp4_fast_tests;
#[path = "metal4_dense_moe/prefill_fast_tests.rs"]
mod prefill_fast_tests;
#[path = "metal4_dense_moe/prefill_lm_fast_tests.rs"]
mod prefill_lm_fast_tests;
#[path = "metal4_dense_moe/relu2_tests.rs"]
mod relu2_tests;
