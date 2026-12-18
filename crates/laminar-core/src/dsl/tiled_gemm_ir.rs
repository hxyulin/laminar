//! Composable Tiled GEMM Descriptor IR (`TiledGemmSpec`) with pluggable [`FormatCodec`]
//! operand decoding and shared [`TileExpr`] epilogue DAGs.
//!
//! Unifies MMA / simdgroup-matrix tiled matrix multiplication (`C[M, N] = epilogue(A @ B^T)`)
//! across CUDA (`sm_120a` / `sm_89` / `sm_80` Tensor Core MMA with `cp.async` pipelining,
//! bank-conflict-free SMEM swizzle, PDL safety, and 0 spills) and Apple Silicon Metal
//! (`simdgroup_matrix` 8x8 tiles with threadgroup staging), plus portable Vulkan GLSL and C++20
//! CPU fallbacks.

use std::collections::BTreeSet;

use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};

use crate::dsl::{
    codec::{CompanionNaming, FormatCodec},
    schedule::{
        KReductionOrder, L2Swizzle, LoadPolicy, MmaInst, OccupancyContract, PdlPolicy, ReduceScope,
        StagingMode, TileSchedule, WarpSpecialize,
    },
    spec::{ArgRole, KernelArgSpec, MemLayout, QuantEncoding},
    tile_ir::{TileExpr, TileParam},
};

/// Shared-memory / L2 swizzle strategy for [`TiledGemmSpec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TiledGemmSwizzle {
    /// Linear unswizzled shared-memory staging.
    None,
    /// 128-byte XOR bank-conflict-free swizzle (`(chunk ^ (row & mask)) << 4`).
    #[default]
    Xor128B,
    /// Stride-padded shared memory (`BK + 16` bytes) avoiding 32-bank conflicts for INT8/FP8.
    Pad16B,
    /// 2D CTA rasterization swizzle improving L2 cache reuse across M/N tiles.
    L2Raster,
}

impl TiledGemmSwizzle {
    /// Canonical lowercase `.lam` keyword.
    #[must_use]
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Xor128B => "xor_128b",
            Self::Pad16B => "pad_16b",
            Self::L2Raster => "l2_raster",
        }
    }
}

/// Complete composable Tiled GEMM IR descriptor (`KernelBody::TiledGemmDesc`).
#[expect(
    clippy::struct_excessive_bools,
    reason = "Explicit orthogonal matrix-layout and ABI flags (trans_a, trans_b, accumulate, interleaved_scales)."
)]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TiledGemmSpec {
    /// Nominal output rows (`M`).
    pub m: usize,
    /// Nominal output columns (`N`).
    pub n: usize,
    /// Nominal inner reduction dimension (`K`).
    pub k: usize,
    /// CTA tile height (`BM`, e.g. `64` or `128`).
    pub bm: u32,
    /// CTA tile width (`BN`, e.g. `64` or `128`).
    pub bn: u32,
    /// CTA inner K-step (`BK`, e.g. `32` or `64`).
    pub bk: u32,
    /// RHS / weight matrix encoding (`B`, lowered via [`FormatCodec`]).
    pub weight_enc: QuantEncoding,
    /// LHS / activation matrix encoding (`A`).
    pub act_enc: QuantEncoding,
    /// Output matrix encoding (`C`).
    pub out_enc: QuantEncoding,
    /// Software pipeline depth in CTA shared memory (`1`, `2`, or `3`).
    #[serde(default = "default_stages")]
    pub stages: u32,
    /// Shared-memory / L2 swizzle strategy.
    #[serde(default)]
    pub swizzle: TiledGemmSwizzle,
    /// Transpose LHS matrix `A` (`[K, M]` when `true`, `[M, K]` when `false`).
    #[serde(default)]
    pub trans_a: bool,
    /// Transpose RHS matrix `B` (`[N, K]` when `true`, `[K, N]` when `false`).
    #[serde(default = "default_true")]
    pub trans_b: bool,
    /// Accumulate into existing `C` (`C += epilogue(acc)`) instead of overwriting.
    #[serde(default)]
    pub accumulate: bool,
    /// When `true`, emits the exact interleaved Siphon INT8/FP8 GEMM ABI
    /// `(x_q, x_scale, w_q, w_scale, out, m, n, k)` where the first two `extra_params`
    /// are per-row `x_scale` and per-col `w_scale` buffers.
    #[serde(default)]
    pub interleaved_scales: bool,
    /// Typed extra epilogue parameters (e.g. `bias`, `residual`, `x_scale`, `w_scale`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_params: Vec<TileParam>,
    /// Optional fused [`TileExpr`] epilogue DAG evaluated per output element `(row, elem=col)`
    /// over accumulator `acc` (and `outer_scale` for NVFP4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epilogue: Option<TileExpr>,
}

const fn default_stages() -> u32 {
    2
}

const fn default_true() -> bool {
    true
}

impl TiledGemmSpec {
    /// Returns the weight [`FormatCodec`] if supported.
    #[must_use]
    pub const fn weight_codec(&self) -> Option<FormatCodec> {
        FormatCodec::for_encoding(self.weight_enc)
    }

    /// Returns the activation [`FormatCodec`] if supported.
    #[must_use]
    pub const fn act_codec(&self) -> Option<FormatCodec> {
        FormatCodec::for_encoding(self.act_enc)
    }

    /// Returns the output [`FormatCodec`] if supported.
    #[must_use]
    pub const fn out_codec(&self) -> Option<FormatCodec> {
        FormatCodec::for_encoding(self.out_enc)
    }

    /// Returns the ordered CUDA C ABI parameter list.
    #[must_use]
    pub fn full_cuda_params(&self) -> Vec<TileParam> {
        if self.interleaved_scales && self.extra_params.len() >= 2 {
            let mut params = vec![
                TileParam::Buffer {
                    name: "x_q".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: self.act_enc,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                self.extra_params[0].clone(),
                TileParam::Buffer {
                    name: "w_q".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: self.weight_enc,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
                self.extra_params[1].clone(),
                TileParam::Buffer {
                    name: "out".to_owned(),
                    role: ArgRole::Output,
                    encoding: self.out_enc,
                    read_only: false,
                    layout: MemLayout::RowMajor,
                    shape: None,
                },
            ];
            params.extend(self.extra_params[2..].iter().cloned());
            params.push(TileParam::Scalar {
                name: "m".to_owned(),
                encoding: QuantEncoding::I32,
            });
            params.push(TileParam::Scalar {
                name: "n".to_owned(),
                encoding: QuantEncoding::I32,
            });
            params.push(TileParam::Scalar {
                name: "k".to_owned(),
                encoding: QuantEncoding::I32,
            });
            return params;
        }

        let codec = self
            .weight_codec()
            .unwrap_or_else(|| FormatCodec::for_encoding(QuantEncoding::Bf16).expect("bf16 codec"));
        let mut params = Vec::new();
        params.push(TileParam::Buffer {
            name: "a".to_owned(),
            role: ArgRole::ActivationIn,
            encoding: self.act_enc,
            read_only: true,
            layout: MemLayout::RowMajor,
            shape: None,
        });
        params.extend(codec.abi_params(
            "b",
            ArgRole::ReadOnlyWeight,
            true,
            CompanionNaming::LongSuffix,
        ));
        params.push(TileParam::Buffer {
            name: "c".to_owned(),
            role: ArgRole::Output,
            encoding: self.out_enc,
            read_only: false,
            layout: MemLayout::RowMajor,
            shape: None,
        });
        params.extend(self.extra_params.iter().cloned());
        params.push(TileParam::Scalar {
            name: "M".to_owned(),
            encoding: QuantEncoding::I32,
        });
        params.push(TileParam::Scalar {
            name: "N".to_owned(),
            encoding: QuantEncoding::I32,
        });
        params.push(TileParam::Scalar {
            name: "K".to_owned(),
            encoding: QuantEncoding::I32,
        });
        params
    }

    /// Converts the full CUDA ABI into `(args, scalars, param_is_arg)` for `codegen_rust` and
    /// `typecheck`.
    #[must_use]
    pub fn to_cuda_abi(&self) -> (Vec<KernelArgSpec>, Vec<(String, String)>, Vec<bool>) {
        let full = self.full_cuda_params();
        let mut args = Vec::new();
        let mut scalars = Vec::new();
        let mut param_is_arg = Vec::with_capacity(full.len());
        for p in full {
            match p {
                TileParam::Buffer {
                    name,
                    role,
                    encoding,
                    read_only,
                    layout,
                    shape,
                } => {
                    args.push(KernelArgSpec {
                        name,
                        role,
                        encoding,
                        layout,
                        read_only,
                        shape,
                    });
                    param_is_arg.push(true);
                }
                TileParam::Scalar { name, encoding } => {
                    let c_ty = match encoding {
                        QuantEncoding::I32 => "int",
                        QuantEncoding::U32 => "uint32_t",
                        QuantEncoding::I64 => "int64_t",
                        QuantEncoding::U64 => "uint64_t",
                        QuantEncoding::F32 => "float",
                        QuantEncoding::F64 => "double",
                        other => other.cuda_storage_type(),
                    };
                    scalars.push((name, c_ty.to_owned()));
                    param_is_arg.push(false);
                }
            }
        }
        (args, scalars, param_is_arg)
    }

    /// Returns read-only weight parameter names safe ahead of `pdl_wait()`.
    #[must_use]
    pub fn read_only_param_names(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for p in self.full_cuda_params() {
            if let TileParam::Buffer { name, role, .. } = p
                && role.safe_before_pdl_wait()
            {
                out.insert(name);
            }
        }
        out
    }

    /// Synthesizes a clean default [`TileSchedule`] matched to this descriptor's tile geometry.
    #[must_use]
    pub fn default_schedule(&self) -> TileSchedule {
        let mma = match (self.act_enc, self.weight_enc) {
            (QuantEncoding::Int8, QuantEncoding::Int8) => MmaInst::CudaM16n8k32Int8,
            (QuantEncoding::Fp8E4m3, QuantEncoding::Fp8E4m3) => MmaInst::CudaM16n8k32Fp8F16Accum,
            (QuantEncoding::F16, QuantEncoding::F16) => MmaInst::CudaM16n8k16F16,
            _ => MmaInst::CudaM16n8k16Bf16,
        };
        let block_threads = if self.bm >= 128 || self.bn >= 128 {
            256
        } else {
            128
        };
        TileSchedule {
            block_threads,
            rows_per_warp: 1,
            tile_m: self.bm.max(16),
            tile_n: self.bn.max(16),
            tile_k: self.bk.max(16),
            split_k: 1,
            vec_bytes: 16,
            unroll: 2,
            load_policy: if self.stages >= 2 {
                LoadPolicy::CpAsync
            } else {
                LoadPolicy::CachedCa
            },
            stages: self.stages.max(1),
            preload_stages: 0,
            reduce_scope: ReduceScope::Warp,
            mma,
            pdl: PdlPolicy::disabled(),
            occupancy: OccupancyContract {
                min_blocks_per_sm: 1,
                max_registers: None,
                max_spills: 0,
                max_dynamic_smem: 0,
                smem_carveout: None,
            },
            staging: StagingMode::Smem,
            l2_swizzle: if self.swizzle == TiledGemmSwizzle::L2Raster {
                L2Swizzle::RowGroup { group_m: 8 }
            } else {
                L2Swizzle::None
            },
            k_reduce: KReductionOrder::Default,
            warp_spec: WarpSpecialize::None,
        }
    }

    /// Estimates CTA shared-memory bytes required by this tiled GEMM descriptor.
    #[must_use]
    pub fn estimated_smem_bytes(&self) -> usize {
        let stages = self.stages.clamp(1, 3) as usize;
        let bm = self.bm as usize;
        let bn = self.bn as usize;
        let bk = self.bk as usize;
        match (self.act_enc, self.weight_enc) {
            (QuantEncoding::Int8, QuantEncoding::Int8)
            | (QuantEncoding::Fp8E4m3, QuantEncoding::Fp8E4m3) => {
                let stride = match self.swizzle {
                    TiledGemmSwizzle::Pad16B => bk + 16,
                    _ => bk,
                };
                stages * (bm + bn) * stride
            }
            _ => {
                // BF16 / F16 / dequant-to-BF16 staging tiles (2 bytes per element)
                let stride = match self.swizzle {
                    TiledGemmSwizzle::Pad16B => bk + 8,
                    _ => bk,
                };
                stages * (bm + bn) * stride * 2
            }
        }
    }

    /// Validates structural invariants of this tiled GEMM descriptor.
    ///
    /// # Errors
    /// Returns an error if dimensions, tile geometry, codecs, or epilogue references are invalid.
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(self.m > 0, "tiled_gemm `m` must be > 0");
        ensure!(self.n > 0, "tiled_gemm `n` must be > 0");
        ensure!(self.k > 0, "tiled_gemm `k` must be > 0");
        ensure!(
            self.bm >= 16 && self.bm.is_multiple_of(16),
            "tiled_gemm `bm` ({}) must be a multiple of 16",
            self.bm
        );
        ensure!(
            self.bn >= 16 && self.bn.is_multiple_of(16),
            "tiled_gemm `bn` ({}) must be a multiple of 16",
            self.bn
        );
        ensure!(
            self.bk >= 16 && self.bk.is_multiple_of(16),
            "tiled_gemm `bk` ({}) must be a multiple of 16",
            self.bk
        );
        ensure!(
            (1..=4).contains(&self.stages),
            "tiled_gemm `stages` ({}) must be in 1..=4",
            self.stages
        );
        ensure!(
            self.weight_codec().is_some(),
            "tiled_gemm unsupported weight encoding `{}`",
            self.weight_enc
        );
        ensure!(
            self.act_codec().is_some(),
            "tiled_gemm unsupported activation encoding `{}`",
            self.act_enc
        );
        ensure!(
            self.out_codec().is_some(),
            "tiled_gemm unsupported output encoding `{}`",
            self.out_enc
        );
        ensure!(
            matches!(
                self.out_enc,
                QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::F32
            ),
            "tiled_gemm output encoding must be bf16, f16, or f32 (got `{}`)",
            self.out_enc
        );
        if self.interleaved_scales {
            ensure!(
                self.extra_params.len() >= 2,
                "tiled_gemm with `interleaved_scales = true` requires at least 2 extra_params (x_scale, w_scale)"
            );
        }

        // Validate epilogue references against declared params + accumulator symbols.
        let full = self.full_cuda_params();
        let mut buf_names = BTreeSet::new();
        let mut scalar_names = BTreeSet::new();
        for p in &full {
            match p {
                TileParam::Buffer { name, .. } => {
                    if !buf_names.insert(name.as_str()) {
                        bail!("duplicate tiled_gemm buffer parameter `{name}`");
                    }
                }
                TileParam::Scalar { name, .. } => {
                    if !scalar_names.insert(name.as_str()) {
                        bail!("duplicate tiled_gemm scalar parameter `{name}`");
                    }
                }
            }
        }
        if let Some(ref ep) = self.epilogue {
            let mut vars = BTreeSet::new();
            vars.insert("acc");
            if self
                .weight_codec()
                .is_some_and(FormatCodec::has_outer_scale)
            {
                vars.insert("outer_scale");
            }
            validate_epilogue_expr(ep, &buf_names, &scalar_names, &vars)?;
        }
        Ok(())
    }
}

fn validate_epilogue_expr(
    expr: &TileExpr,
    bufs: &BTreeSet<&str>,
    scalars: &BTreeSet<&str>,
    vars: &BTreeSet<&str>,
) -> anyhow::Result<()> {
    match expr {
        TileExpr::LoadTile { .. } | TileExpr::LoadPtrTile { .. } => {
            bail!("tiled_gemm epilogue uses scalar `load_scalar(buf, idx)`, not `load_tile`")
        }
        TileExpr::LoadScalar { buf, .. } => {
            ensure!(
                bufs.contains(buf.as_str()),
                "tiled_gemm epilogue references undeclared buffer `{buf}`"
            );
            Ok(())
        }
        TileExpr::LoadScalarOpt { buf, default, .. } => {
            ensure!(
                bufs.contains(buf.as_str()),
                "tiled_gemm epilogue references undeclared buffer `{buf}`"
            );
            validate_epilogue_expr(default, bufs, scalars, vars)
        }
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            validate_epilogue_expr(cond, bufs, scalars, vars)?;
            validate_epilogue_expr(then_val, bufs, scalars, vars)?;
            validate_epilogue_expr(else_val, bufs, scalars, vars)
        }
        TileExpr::Param(p) => {
            ensure!(
                scalars.contains(p.as_str()),
                "tiled_gemm epilogue references undeclared scalar param `{p}`"
            );
            Ok(())
        }
        TileExpr::Var(v) => {
            ensure!(
                vars.contains(v.as_str()),
                "tiled_gemm epilogue references unknown variable `{v}`"
            );
            Ok(())
        }
        TileExpr::ConstF32(_) | TileExpr::ConstI32(_) | TileExpr::IndexAsF32(_) => Ok(()),
        TileExpr::Unary { operand, .. } => validate_epilogue_expr(operand, bufs, scalars, vars),
        TileExpr::Binary { lhs, rhs, .. } => {
            validate_epilogue_expr(lhs, bufs, scalars, vars)?;
            validate_epilogue_expr(rhs, bufs, scalars, vars)
        }
        TileExpr::Fma { a, b, c } => {
            validate_epilogue_expr(a, bufs, scalars, vars)?;
            validate_epilogue_expr(b, bufs, scalars, vars)?;
            validate_epilogue_expr(c, bufs, scalars, vars)
        }
        TileExpr::Macro { args, .. } => {
            for a in args {
                validate_epilogue_expr(a, bufs, scalars, vars)?;
            }
            Ok(())
        }
        TileExpr::Reduce { .. } | TileExpr::Mean(_) | TileExpr::Fwht256(_) => {
            bail!("tiled_gemm epilogue cannot contain CTA-wide reductions")
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        dsl::{KernelContract, TargetArch},
        lang::{format_lam_file, parse_lam},
        target::TargetSpec,
    };

    #[test]
    fn tiled_gemm_descriptors_roundtrip_and_emit_all_backends() {
        let src = include_str!("../../../../stdlib/tiled_gemm_descriptors.lam");
        let progs = parse_lam(src).expect("parse tiled_gemm_descriptors.lam");
        assert_eq!(progs.len(), 4);
        assert_eq!(
            format_lam_file(&progs),
            src,
            "tiled_gemm_descriptors.lam must be canonically formatted"
        );
        for prog in &progs {
            for arch in [
                TargetArch::CudaSm120a,
                TargetArch::CudaSm89,
                TargetArch::Metal,
                TargetArch::VulkanCoopMat,
                TargetArch::CpuNeon,
            ] {
                let adapted = prog.adapted_for(arch);
                let emitted = adapted
                    .emit(arch)
                    .unwrap_or_else(|e| panic!("emit {} for {arch}: {e:#}", prog.name));
                assert_ne!(emitted.source, "");
            }
            let rtx5090 = TargetSpec::from_preset("rtx5090").unwrap();
            let contract =
                KernelContract::from_program(&prog.name, prog.clone()).with_auto_tactics(&rtx5090);
            assert!(
                contract.tactics.len() >= 3,
                "expected multiple auto tactics for {}",
                prog.name
            );
        }
    }
}
