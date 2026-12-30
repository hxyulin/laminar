//! Thin AMD ROCm / HIP C++ backend entrypoint delegating to [`crate::dsl::emit_block_gpu_cpp`].

use crate::dsl::{
    block_ir::BlockKernel,
    emit_block_gpu_cpp::{self, GpuCppDialect, emit_block_kernel_gpu_cpp},
    spec::QuantEncoding,
};

/// Maps a [`QuantEncoding`] to its `hiprtc`-safe C++ storage type (`uint16_t` for BF16/F16).
#[must_use]
pub const fn rocm_quant_storage_type(enc: QuantEncoding) -> &'static str {
    emit_block_gpu_cpp::rocm_quant_storage_type(enc)
}

/// Emits a verified [`BlockKernel`] as an `extern "C" __global__` HIP C++ kernel into `out`.
///
/// Returns `kernel.launch.default_grid`.
pub fn emit_block_kernel_rocm(out: &mut String, kernel: &BlockKernel) -> [u32; 3] {
    emit_block_kernel_gpu_cpp(out, kernel, GpuCppDialect::Rocm)
}

/// Escapes HIP/C++ reserved identifiers that may appear as `.lam` parameter names.
#[must_use]
pub fn rocm_safe_ident(name: &str) -> String {
    GpuCppDialect::Rocm.safe_ident(name)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::dsl::{
        ArgRole, BlockExpr, BlockKernel, BlockStmt, KernelArgSpec, LaunchGeometry, MemLayout,
        MmaSourceKind, MmaTailGuard, MmaTileOp, PdlPolicy, QuantEncoding, ScalarType, SharedAlloc,
        TileMmaCompute, TileMmaDirectDst,
        abi::{KernelAbi, KernelAbiParam, ScalarParam},
    };

    fn make_mma_kernel(m: u32, n: u32, k: u32, a_ty: ScalarType, b_ty: ScalarType) -> BlockKernel {
        BlockKernel {
            name: "test_rocm_mma".to_owned(),
            abi: KernelAbi {
                params: vec![
                    KernelAbiParam::Buffer(KernelArgSpec {
                        name: "a".to_owned(),
                        role: ArgRole::ActivationIn,
                        encoding: QuantEncoding::Bf16,
                        read_only: true,
                        layout: MemLayout::RowMajor,
                        shape: None,
                    }),
                    KernelAbiParam::Buffer(KernelArgSpec {
                        name: "b".to_owned(),
                        role: ArgRole::ReadOnlyWeight,
                        encoding: QuantEncoding::Bf16,
                        read_only: true,
                        layout: MemLayout::RowMajor,
                        shape: None,
                    }),
                    KernelAbiParam::Buffer(KernelArgSpec {
                        name: "c".to_owned(),
                        role: ArgRole::Output,
                        encoding: QuantEncoding::Bf16,
                        read_only: false,
                        layout: MemLayout::RowMajor,
                        shape: None,
                    }),
                    KernelAbiParam::Scalar(ScalarParam {
                        name: "m_dim".to_owned(),
                        encoding: QuantEncoding::U32,
                    }),
                    KernelAbiParam::Scalar(ScalarParam {
                        name: "n_dim".to_owned(),
                        encoding: QuantEncoding::U32,
                    }),
                    KernelAbiParam::Scalar(ScalarParam {
                        name: "k_dim".to_owned(),
                        encoding: QuantEncoding::U32,
                    }),
                ],
            },
            launch: LaunchGeometry {
                block_dim: [128, 1, 1],
                default_grid: [1, 1, 1],
                min_blocks_per_sm: 2,
                cluster_size: 0,
            },
            pdl: PdlPolicy::default(),
            pdl_readonly_buffers: BTreeSet::new(),
            shared_allocs: vec![SharedAlloc::new(
                "s_c",
                ScalarType::F32,
                (m * n) as usize,
                0,
            )],
            body: vec![BlockStmt::MmaTile(MmaTileOp {
                label: "mma0".to_owned(),
                m,
                n,
                k,
                a_src: MmaSourceKind::DeviceTensor,
                b_src: MmaSourceKind::DeviceTensor,
                a_buf: "a".to_owned(),
                b_buf: "b".to_owned(),
                in_dynamic_loop: false,
                compute: Some(Box::new(TileMmaCompute {
                    c_shared: "s_c".to_owned(),
                    a_ty,
                    b_ty,
                    transpose_b: true,
                    lda: BlockExpr::Var("k_dim".to_owned()),
                    ldb: BlockExpr::Var("k_dim".to_owned()),
                    a_offset: BlockExpr::u32_lit(0),
                    b_offset: BlockExpr::u32_lit(0),
                    m_valid: BlockExpr::Var("m_dim".to_owned()),
                    n_valid: BlockExpr::Var("n_dim".to_owned()),
                    zero_init_c: true,
                    direct_dst: Some(TileMmaDirectDst {
                        dst_buf: "c".to_owned(),
                        dst_ty: ScalarType::Bf16,
                        ldc: BlockExpr::Var("n_dim".to_owned()),
                        c_offset: BlockExpr::u32_lit(0),
                        add_inplace: false,
                    }),
                })),
                fast_body: Vec::new(),
                tail_guard: MmaTailGuard::StaticallyFull,
            })],
            grid_exprs: None,
            scalar_source: None,
        }
    }

    #[test]
    fn tile_mma_compute_emits_gfx12_bf16_wmma_and_keeps_scalar_fallback() {
        let k_bf16 = make_mma_kernel(32, 32, 32, ScalarType::Bf16, ScalarType::Bf16);
        let mut src_bf16 = String::new();
        emit_block_kernel_rocm(&mut src_bf16, &k_bf16);
        assert!(
            src_bf16.contains("laminar_rocm::wmma_bf16_16x16x16(_ra, _rb, _acc)"),
            "expected native gfx12 bf16 WMMA call in emitted ROCm source"
        );
        assert!(src_bf16.contains("#if defined(__gfx1201__)"));
        assert!(src_bf16.contains("#else"));

        let half_kernel = make_mma_kernel(32, 32, 32, ScalarType::F16, ScalarType::F16);
        let mut half_src = String::new();
        emit_block_kernel_rocm(&mut half_src, &half_kernel);
        assert!(
            half_src.contains("laminar_rocm::wmma_f16_16x16x16(_ra, _rb, _acc)"),
            "expected native gfx12 f16 WMMA call in emitted ROCm source"
        );
        assert!(half_src.contains("laminar_rocm::float16x8_t"));
        assert!(half_src.contains("#if defined(__gfx1201__)"));
        assert!(half_src.contains("#else"));

        let k_small = make_mma_kernel(8, 8, 8, ScalarType::Bf16, ScalarType::Bf16);
        let mut src_small = String::new();
        emit_block_kernel_rocm(&mut src_small, &k_small);
        assert!(!src_small.contains("wmma_bf16_16x16x16"));
        assert!(!src_small.contains("wmma_f16_16x16x16"));
        assert!(src_small.contains("fmaf("));

        let k_f32 = make_mma_kernel(16, 16, 16, ScalarType::F32, ScalarType::F32);
        let mut src_f32 = String::new();
        emit_block_kernel_rocm(&mut src_f32, &k_f32);
        assert!(!src_f32.contains("wmma_bf16_16x16x16"));
        assert!(!src_f32.contains("wmma_f16_16x16x16"));
        assert!(src_f32.contains("fmaf("));
    }
}
