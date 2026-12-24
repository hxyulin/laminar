//! Tile MMA (`MmaTile`, `FragZero`, `MmaAccum`, `FragStore`) emitters for CUDA PTX and ROCm WMMA.

use std::fmt::Write as _;

use crate::dsl::{
    block_ir::{FragStoreOp, MmaAccumOp, MmaTailGuard, MmaTileOp, ScalarType, TileMmaCompute},
    emit_block_common::c_swizzle_offset,
};

use super::{GpuCppDialect, GpuCppPrinter};

impl GpuCppPrinter {
    #[expect(
        clippy::too_many_lines,
        reason = "Emits CUDA PTX mma.sync / ROCm gfx12 WMMA + shared cooperative FMA fallback for MmaTile."
    )]
    pub(super) fn emit_tile_mma_compute(
        &self,
        out: &mut String,
        mma: &MmaTileOp,
        comp: &TileMmaCompute,
        indent: usize,
    ) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let a_buf = self.dialect.safe_ident(&mma.a_buf);
        let b_buf = self.dialect.safe_ident(&mma.b_buf);
        let c_buf = self.dialect.safe_ident(&comp.c_shared);
        let lda = self.emit_expr(&comp.lda);
        let ldb = self.emit_expr(&comp.ldb);
        let a_off = self.emit_expr(&comp.a_offset);
        let b_off = self.emit_expr(&comp.b_offset);
        let mv = self.emit_expr(&comp.m_valid);
        let nv = self.emit_expr(&comp.n_valid);
        let (m, n, k) = (mma.m, mma.n, mma.k);
        let a_elem = self.dialect.elem_to_f32(
            comp.a_ty,
            &format!(
                "{a_buf}[_a_off + static_cast<size_t>(_r) * static_cast<size_t>(_lda) + static_cast<size_t>(_kk)]"
            ),
        );
        let b_idx = if comp.transpose_b {
            "_b_off + static_cast<size_t>(_c) * static_cast<size_t>(_ldb) + static_cast<size_t>(_kk)"
        } else {
            "_b_off + static_cast<size_t>(_kk) * static_cast<size_t>(_ldb) + static_cast<size_t>(_c)"
        };
        let b_elem = self
            .dialect
            .elem_to_f32(comp.b_ty, &format!("{b_buf}[{b_idx}]"));
        let mn_total = m * n;

        let _ = writeln!(
            out,
            "{pad}{{\n\
             {pad1}const uint32_t _lda = static_cast<uint32_t>({lda});\n\
             {pad1}const uint32_t _ldb = static_cast<uint32_t>({ldb});\n\
             {pad1}const size_t _a_off = static_cast<size_t>({a_off});\n\
             {pad1}const size_t _b_off = static_cast<size_t>({b_off});\n\
             {pad1}const uint32_t _mv = min(static_cast<uint32_t>({mv}), {m}u);\n\
             {pad1}const uint32_t _nv = min(static_cast<uint32_t>({nv}), {n}u);"
        );
        let (init_acc, store_stmt, oob_else) = if let Some(d) = &comp.direct_dst {
            let ldc = self.emit_expr(&d.ldc);
            let c_off = self.emit_expr(&d.c_offset);
            let _ = writeln!(
                out,
                "{pad1}const uint32_t _ldc = static_cast<uint32_t>({ldc});\n\
                 {pad1}const size_t _c_off = static_cast<size_t>({c_off});"
            );
            let d_buf = self.dialect.safe_ident(&d.dst_buf);
            let di = "_c_off + static_cast<size_t>(_r) * static_cast<size_t>(_ldc) + static_cast<size_t>(_c)";
            let init = if d.add_inplace {
                self.dialect
                    .elem_to_f32(d.dst_ty, &format!("{d_buf}[{di}]"))
            } else {
                "0.0f".to_owned()
            };
            let store = format!(
                "{d_buf}[{di}] = {};",
                self.dialect.f32_to_elem(d.dst_ty, "_acc")
            );
            (init, store, String::new())
        } else {
            let init = if comp.zero_init_c {
                "0.0f".to_owned()
            } else {
                format!("{c_buf}[_mn]")
            };
            let oob = if comp.zero_init_c {
                format!(" else {{ {c_buf}[_mn] = 0.0f; }}")
            } else {
                String::new()
            };
            (init, format!("{c_buf}[_mn] = _acc;"), oob)
        };

        let can_hw = ((comp.a_ty == ScalarType::Bf16 && comp.b_ty == ScalarType::Bf16)
            || (comp.a_ty == ScalarType::F16 && comp.b_ty == ScalarType::F16))
            && m > 0
            && n > 0
            && k > 0
            && m.is_multiple_of(16)
            && n.is_multiple_of(16)
            && k.is_multiple_of(16)
            && self.block_threads >= 32
            && self.block_threads.is_multiple_of(32);

        if can_hw {
            let tiles_m = m / 16;
            let tiles_n = n / 16;
            let total_tiles = tiles_m * tiles_n;
            match self.dialect {
                GpuCppDialect::Cuda { .. } => {
                    self.emit_tile_mma_cuda_ptx(
                        out,
                        comp,
                        &a_buf,
                        &b_buf,
                        &c_buf,
                        n,
                        k,
                        tiles_n,
                        total_tiles,
                        &pad1,
                    );
                }
                GpuCppDialect::Rocm => {
                    self.emit_tile_mma_rocm_wmma(
                        out,
                        comp,
                        &a_buf,
                        &b_buf,
                        &c_buf,
                        n,
                        k,
                        tiles_n,
                        total_tiles,
                        &pad1,
                    );
                }
            }
            let _ = writeln!(out, "#else");
        }

        let _ = writeln!(
            out,
            "{pad1}const uint32_t _tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;\n\
             {pad1}const uint32_t _nt = blockDim.x * blockDim.y * blockDim.z;\n\
             {pad1}for (uint32_t _mn = _tid; _mn < {mn_total}u; _mn += _nt) {{\n\
             {pad1}    uint32_t _r = _mn / {n}u;\n\
             {pad1}    uint32_t _c = _mn % {n}u;\n\
             {pad1}    if (_r < _mv && _c < _nv) {{\n\
             {pad1}        float _acc = {init_acc};\n\
             {pad1}        for (uint32_t _kk = 0u; _kk < {k}u; ++_kk) {{\n\
             {pad1}            _acc = fmaf({a_elem}, {b_elem}, _acc);\n\
             {pad1}        }}\n\
             {pad1}        {store_stmt}\n\
             {pad1}    }}{oob_else}\n\
             {pad1}}}"
        );
        if can_hw {
            let _ = writeln!(out, "#endif");
        }
        let _ = writeln!(out, "{pad}}}");
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Internal helper for CUDA mma.sync TileMmaCompute."
    )]
    fn emit_tile_mma_cuda_ptx(
        &self,
        out: &mut String,
        comp: &TileMmaCompute,
        a_buf: &str,
        b_buf: &str,
        c_buf: &str,
        n: u32,
        k: u32,
        tiles_n: u32,
        total_tiles: u32,
        pad1: &str,
    ) {
        let ptx_ty = if comp.a_ty == ScalarType::F16 {
            "f16"
        } else {
            "bf16"
        };
        let b_expr = |col_var: &str, k_var: &str| {
            if comp.transpose_b {
                format!(
                    "_b_u16[_b_off + static_cast<size_t>({col_var}) * static_cast<size_t>(_ldb) + static_cast<size_t>({k_var})]"
                )
            } else {
                format!(
                    "_b_u16[_b_off + static_cast<size_t>({k_var}) * static_cast<size_t>(_ldb) + static_cast<size_t>({col_var})]"
                )
            }
        };
        let coords = [
            ("_c0[0]", "_r0", "_cl0"),
            ("_c0[1]", "_r0", "_cl1"),
            ("_c0[2]", "_r1", "_cl0"),
            ("_c0[3]", "_r1", "_cl1"),
            ("_c1[0]", "_r0", "_cr0"),
            ("_c1[1]", "_r0", "_cr1"),
            ("_c1[2]", "_r1", "_cr0"),
            ("_c1[3]", "_r1", "_cr1"),
        ];
        let mut mma_load_c = String::new();
        let mut mma_store_c = String::new();
        if let Some(d) = &comp.direct_dst {
            let d_buf = self.dialect.safe_ident(&d.dst_buf);
            for (acc_ref, rv, cv) in coords {
                let di = format!(
                    "_c_off + static_cast<size_t>({rv}) * static_cast<size_t>(_ldc) + static_cast<size_t>({cv})"
                );
                if d.add_inplace {
                    let rd = self
                        .dialect
                        .elem_to_f32(d.dst_ty, &format!("{d_buf}[{di}]"));
                    let _ = writeln!(
                        mma_load_c,
                        "{pad1}    if ({rv} < _mv && {cv} < _nv) {acc_ref} = {rd};"
                    );
                }
                let wr = format!(
                    "{d_buf}[{di}] = {};",
                    self.dialect.f32_to_elem(d.dst_ty, acc_ref)
                );
                let _ = writeln!(mma_store_c, "{pad1}    if ({rv} < _mv && {cv} < _nv) {wr}");
            }
        } else {
            for (acc_ref, rv, cv) in coords {
                let ci = format!("{rv} * {n}u + {cv}");
                if !comp.zero_init_c {
                    let _ = writeln!(
                        mma_load_c,
                        "{pad1}    if ({rv} < _mv && {cv} < _nv) {acc_ref} = {c_buf}[{ci}];"
                    );
                }
                if comp.zero_init_c {
                    let _ = writeln!(
                        mma_store_c,
                        "{pad1}    if ({rv} < _mv && {cv} < _nv) {{ {c_buf}[{ci}] = {acc_ref}; }} else {{ {c_buf}[{ci}] = 0.0f; }}"
                    );
                } else {
                    let _ = writeln!(
                        mma_store_c,
                        "{pad1}    if ({rv} < _mv && {cv} < _nv) {c_buf}[{ci}] = {acc_ref};"
                    );
                }
            }
        }
        let _ = writeln!(
            out,
            "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n\
             {pad1}const uint32_t _tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;\n\
             {pad1}const uint32_t _nt = blockDim.x * blockDim.y * blockDim.z;\n\
             {pad1}const uint32_t _warp = _tid >> 5u, _lane = _tid & 31u, _nw = _nt >> 5u;\n\
             {pad1}const uint32_t _gid = _lane >> 2u, _t4 = _lane & 3u;\n\
             {pad1}const uint16_t* _a_u16 = reinterpret_cast<const uint16_t*>({a_buf});\n\
             {pad1}const uint16_t* _b_u16 = reinterpret_cast<const uint16_t*>({b_buf});\n\
             {pad1}for (uint32_t _tile = _warp; _tile < {total_tiles}u; _tile += _nw) {{\n\
             {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u, _tn = (_tile % {tiles_n}u) * 16u;\n\
             {pad1}    const uint32_t _r0 = _tm + _gid, _r1 = _tm + 8u + _gid;\n\
             {pad1}    const uint32_t _cl0 = _tn + _t4 * 2u, _cl1 = _cl0 + 1u;\n\
             {pad1}    const uint32_t _cr0 = _tn + 8u + _t4 * 2u, _cr1 = _cr0 + 1u;\n\
             {pad1}    const uint32_t _bl = _tn + _gid, _br = _tn + 8u + _gid;\n\
             {pad1}    float _c0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}}, _c1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
             {mma_load_c}\
             {pad1}    #pragma unroll\n\
             {pad1}    for (uint32_t _ks = 0u; _ks < {k}u; _ks += 16u) {{\n\
             {pad1}        const uint32_t _k0 = _ks + _t4 * 2u, _k1 = _k0 + 1u;\n\
             {pad1}        const uint32_t _k2 = _ks + 8u + _t4 * 2u, _k3 = _k2 + 1u;\n\
             {pad1}        uint32_t _a0 = 0u, _a1 = 0u, _a2 = 0u, _a3 = 0u;\n\
             {pad1}        if (_r0 < _mv) {{\n\
             {pad1}            const size_t _ar0 = _a_off + static_cast<size_t>(_r0) * static_cast<size_t>(_lda);\n\
             {pad1}            _a0 = static_cast<uint32_t>(_a_u16[_ar0 + _k0]) | (static_cast<uint32_t>(_a_u16[_ar0 + _k1]) << 16u);\n\
             {pad1}            _a2 = static_cast<uint32_t>(_a_u16[_ar0 + _k2]) | (static_cast<uint32_t>(_a_u16[_ar0 + _k3]) << 16u);\n\
             {pad1}        }}\n\
             {pad1}        if (_r1 < _mv) {{\n\
             {pad1}            const size_t _ar1 = _a_off + static_cast<size_t>(_r1) * static_cast<size_t>(_lda);\n\
             {pad1}            _a1 = static_cast<uint32_t>(_a_u16[_ar1 + _k0]) | (static_cast<uint32_t>(_a_u16[_ar1 + _k1]) << 16u);\n\
             {pad1}            _a3 = static_cast<uint32_t>(_a_u16[_ar1 + _k2]) | (static_cast<uint32_t>(_a_u16[_ar1 + _k3]) << 16u);\n\
             {pad1}        }}\n\
             {pad1}        uint32_t _b0 = 0u, _b1 = 0u;\n\
             {pad1}        if (_bl < _nv) {{ _b0 = static_cast<uint32_t>({lk0}) | (static_cast<uint32_t>({lk1}) << 16u); _b1 = static_cast<uint32_t>({lk2}) | (static_cast<uint32_t>({lk3}) << 16u); }}\n\
             {pad1}        asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.{ptx_ty}.{ptx_ty}.f32 {{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\" : \"+f\"(_c0[0]), \"+f\"(_c0[1]), \"+f\"(_c0[2]), \"+f\"(_c0[3]) : \"r\"(_a0), \"r\"(_a1), \"r\"(_a2), \"r\"(_a3), \"r\"(_b0), \"r\"(_b1));\n\
             {pad1}        _b0 = 0u; _b1 = 0u;\n\
             {pad1}        if (_br < _nv) {{ _b0 = static_cast<uint32_t>({rk0}) | (static_cast<uint32_t>({rk1}) << 16u); _b1 = static_cast<uint32_t>({rk2}) | (static_cast<uint32_t>({rk3}) << 16u); }}\n\
             {pad1}        asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.{ptx_ty}.{ptx_ty}.f32 {{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\" : \"+f\"(_c1[0]), \"+f\"(_c1[1]), \"+f\"(_c1[2]), \"+f\"(_c1[3]) : \"r\"(_a0), \"r\"(_a1), \"r\"(_a2), \"r\"(_a3), \"r\"(_b0), \"r\"(_b1));\n\
             {pad1}    }}\n\
             {mma_store_c}\
             {pad1}}}",
            lk0 = b_expr("_bl", "_k0"),
            lk1 = b_expr("_bl", "_k1"),
            lk2 = b_expr("_bl", "_k2"),
            lk3 = b_expr("_bl", "_k3"),
            rk0 = b_expr("_br", "_k0"),
            rk1 = b_expr("_br", "_k1"),
            rk2 = b_expr("_br", "_k2"),
            rk3 = b_expr("_br", "_k3"),
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Internal helper for ROCm gfx12 WMMA TileMmaCompute."
    )]
    fn emit_tile_mma_rocm_wmma(
        &self,
        out: &mut String,
        comp: &TileMmaCompute,
        a_buf: &str,
        b_buf: &str,
        c_buf: &str,
        n: u32,
        k: u32,
        tiles_n: u32,
        total_tiles: u32,
        pad1: &str,
    ) {
        let (wmma_vec_ty, wmma_conv_fn, wmma_call) = if comp.a_ty == ScalarType::F16 {
            (
                "laminar_rocm::float16x8_t",
                "laminar_rocm::u16_to_f16_bits",
                "laminar_rocm::wmma_f16_16x16x16",
            )
        } else {
            (
                "laminar_rocm::int16x8_t",
                "static_cast<short>",
                "laminar_rocm::wmma_bf16_16x16x16",
            )
        };
        let b_wmma_idx = if comp.transpose_b {
            "_b_off + static_cast<size_t>(_bc) * static_cast<size_t>(_ldb) + static_cast<size_t>(_kk)"
        } else {
            "_b_off + static_cast<size_t>(_kk) * static_cast<size_t>(_ldb) + static_cast<size_t>(_bc)"
        };
        let (wmma_load_c, wmma_store_c, wmma_oob_else) = if let Some(d) = &comp.direct_dst {
            let d_buf = self.dialect.safe_ident(&d.dst_buf);
            let di = "_c_off + static_cast<size_t>(_r) * static_cast<size_t>(_ldc) + static_cast<size_t>(_c)";
            let load_c = if d.add_inplace {
                let rd = self
                    .dialect
                    .elem_to_f32(d.dst_ty, &format!("{d_buf}[{di}]"));
                format!(
                    "{pad1}        #pragma unroll\n\
                     {pad1}        for (uint32_t _i = 0u; _i < 8u; ++_i) {{\n\
                     {pad1}            const uint32_t _r = _tm + _l_half * 8u + _i;\n\
                     {pad1}            if (_r < _mv && _c < _nv) _acc[_i] = {rd};\n\
                     {pad1}        }}\n"
                )
            } else {
                String::new()
            };
            let store_c = format!(
                "{d_buf}[{di}] = {};",
                self.dialect.f32_to_elem(d.dst_ty, "_acc[_i]")
            );
            (load_c, store_c, String::new())
        } else {
            let load_c = if comp.zero_init_c {
                String::new()
            } else {
                format!(
                    "{pad1}        #pragma unroll\n\
                     {pad1}        for (uint32_t _i = 0u; _i < 8u; ++_i) {{\n\
                     {pad1}            const uint32_t _r = _tm + _l_half * 8u + _i;\n\
                     {pad1}            if (_r < _mv && _c < _nv) _acc[_i] = {c_buf}[_r * {n}u + _c];\n\
                     {pad1}        }}\n"
                )
            };
            let oob = if comp.zero_init_c {
                format!(" else {{ {c_buf}[_r * {n}u + _c] = 0.0f; }}")
            } else {
                String::new()
            };
            (load_c, format!("{c_buf}[_r * {n}u + _c] = _acc[_i];"), oob)
        };
        let _ = writeln!(
            out,
            "#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx12__)\n\
             {pad1}const uint32_t _tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;\n\
             {pad1}const uint32_t _nt = blockDim.x * blockDim.y * blockDim.z;\n\
             {pad1}const uint32_t _warp = _tid >> 5u, _lane = _tid & 31u, _nw = _nt >> 5u;\n\
             {pad1}const uint32_t _l_idx = _lane & 15u, _l_half = _lane >> 4u;\n\
             {pad1}for (uint32_t _tile = _warp; _tile < {total_tiles}u; _tile += _nw) {{\n\
             {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u, _tn = (_tile % {tiles_n}u) * 16u;\n\
             {pad1}    const uint32_t _c = _tn + _l_idx;\n\
             {pad1}    laminar_rocm::float8_t _acc = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};\n\
             {wmma_load_c}\
             {pad1}    #pragma unroll\n\
             {pad1}    for (uint32_t _ks = 0u; _ks < {k}u; _ks += 16u) {{\n\
             {pad1}        {wmma_vec_ty} _ra, _rb;\n\
             {pad1}        const uint32_t _ar = _tm + _l_idx, _bc = _tn + _l_idx;\n\
             {pad1}        #pragma unroll\n\
             {pad1}        for (uint32_t _j = 0u; _j < 8u; ++_j) {{\n\
             {pad1}            const uint32_t _kk = _ks + _l_half * 8u + _j;\n\
             {pad1}            const uint16_t _av = (_ar < _mv) ? {a_buf}[_a_off + static_cast<size_t>(_ar) * static_cast<size_t>(_lda) + static_cast<size_t>(_kk)] : 0u;\n\
             {pad1}            const uint16_t _bv = (_bc < _nv) ? {b_buf}[{b_wmma_idx}] : 0u;\n\
             {pad1}            _ra[_j] = {wmma_conv_fn}(_av); _rb[_j] = {wmma_conv_fn}(_bv);\n\
             {pad1}        }}\n\
             {pad1}        _acc = {wmma_call}(_ra, _rb, _acc);\n\
             {pad1}    }}\n\
             {pad1}    #pragma unroll\n\
             {pad1}    for (uint32_t _i = 0u; _i < 8u; ++_i) {{\n\
             {pad1}        const uint32_t _r = _tm + _l_half * 8u + _i;\n\
             {pad1}        if (_r < _mv && _c < _nv) {{ {wmma_store_c} }}{wmma_oob_else}\n\
             {pad1}    }}\n\
             {pad1}}}"
        );
    }

    pub(super) fn emit_frag_zero(
        &mut self,
        out: &mut String,
        name: &str,
        rows: u8,
        cols: u8,
        elem_ty: ScalarType,
        indent: usize,
    ) {
        let pad = "    ".repeat(indent);
        let sname = self.dialect.safe_ident(name);
        let use_hw = rows.is_multiple_of(16)
            && cols.is_multiple_of(16)
            && self.block_threads >= 32
            && self.block_threads.is_multiple_of(32);
        let (tiles_m, tiles_n) = (u32::from(rows) / 16, u32::from(cols) / 16);
        let num_warps = (self.block_threads / 32).max(1);
        let use_2x2 = use_hw
            && tiles_m >= 2
            && tiles_n >= 2
            && tiles_m.is_multiple_of(2)
            && tiles_n.is_multiple_of(2)
            && (tiles_m / 2) * (tiles_n / 2) >= num_warps;
        self.frag_info
            .insert(name.to_owned(), (rows, cols, elem_ty, use_hw, use_2x2));

        if matches!((self.dialect, use_hw), (GpuCppDialect::Rocm, true)) {
            let slots = if use_2x2 {
                ((tiles_m / 2) * (tiles_n / 2)).div_ceil(num_warps).max(1) * 4
            } else {
                (tiles_m * tiles_n).div_ceil(num_warps).max(1)
            };
            let _ = writeln!(
                out,
                "{pad}// FragZero `{name}` ({rows}x{cols} {elem_ty:?}, RDNA4 VGPR float8_t, 2x2={use_2x2})\n\
                 {pad}laminar_rocm::float8_t {sname}[{slots}];\n\
                 {pad}#pragma unroll\n\
                 {pad}for (uint32_t _ti = 0u; _ti < {slots}u; ++_ti) {{ {sname}[_ti] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}}; }}"
            );
        } else {
            let slots = if use_2x2 {
                ((tiles_m / 2) * (tiles_n / 2)).div_ceil(num_warps).max(1) * 32
            } else if use_hw {
                (tiles_m * tiles_n).div_ceil(num_warps).max(1) * 8
            } else {
                (u32::from(rows) * u32::from(cols))
                    .div_ceil(self.block_threads.max(1))
                    .max(1)
            };
            let _ = writeln!(
                out,
                "{pad}// FragZero `{name}` ({rows}x{cols} {elem_ty:?}, register-resident, 2x2={use_2x2})\n\
                 {pad}float {sname}[{slots}] = {{0.0f}};"
            );
        }
    }

    pub(super) fn emit_mma_accum(&self, out: &mut String, ma: &MmaAccumOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let acc = self.dialect.safe_ident(&ma.acc);
        let a_buf = self.dialect.safe_ident(&ma.a_buf);
        let b_buf = self.dialect.safe_ident(&ma.b_buf);
        let a_off = self.emit_expr(&ma.a_offset);
        let a_st = self.emit_expr(&ma.a_stride);
        let b_off = self.emit_expr(&ma.b_offset);
        let b_st = self.emit_expr(&ma.b_stride);
        let (m, n, k) = (u32::from(ma.m), u32::from(ma.n), u32::from(ma.k));
        let (use_hw, use_2x2) = self
            .frag_info
            .get(&ma.acc)
            .map_or((false, false), |info| (info.3, info.4));

        let a_f32 = |r: &str, kk: &str| {
            let rel = c_swizzle_offset(ma.a_swizzle, r, kk, "_a_st");
            self.dialect
                .elem_to_f32(ma.a_ty, &format!("{a_buf}[_a_off + {rel}]"))
        };
        let b_f32 = |c: &str, kk: &str| {
            let rel = if ma.b_transposed {
                c_swizzle_offset(ma.b_swizzle, c, kk, "_b_st")
            } else {
                c_swizzle_offset(ma.b_swizzle, kk, c, "_b_st")
            };
            self.dialect
                .elem_to_f32(ma.b_ty, &format!("{b_buf}[_b_off + {rel}]"))
        };

        let _ = writeln!(
            out,
            "{pad}// MmaAccum `{}` ({m}x{n}x{k}, acc={}, A={}, B={}, 2x2={use_2x2})\n\
             {pad}{{\n\
             {pad1}const uint32_t _tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;\n\
             {pad1}const uint32_t _nt = blockDim.x * blockDim.y * blockDim.z;\n\
             {pad1}const size_t _a_off = static_cast<size_t>({a_off}), _b_off = static_cast<size_t>({b_off});\n\
             {pad1}const uint32_t _a_st = static_cast<uint32_t>({a_st}), _b_st = static_cast<uint32_t>({b_st});",
            ma.label, ma.acc, ma.a_buf, ma.b_buf
        );

        if use_hw {
            match self.dialect {
                GpuCppDialect::Cuda { .. } => {
                    self.emit_mma_accum_cuda(
                        out, ma, &acc, &a_buf, &b_buf, m, n, k, use_2x2, &pad1, &a_f32, &b_f32,
                    );
                }
                GpuCppDialect::Rocm => {
                    self.emit_mma_accum_rocm(
                        out, ma, &acc, &a_buf, &b_buf, m, n, k, use_2x2, &pad1, &a_f32, &b_f32,
                    );
                }
            }
        } else {
            let mn_total = m * n;
            let elems_per_thread = mn_total.div_ceil(self.block_threads.max(1)).max(1);
            let _ = writeln!(
                out,
                "{pad1}for (uint32_t _ei = 0u; _ei < {elems_per_thread}u; ++_ei) {{\n\
                 {pad1}    const uint32_t _mn = _tid + _ei * _nt;\n\
                 {pad1}    if (_mn >= {mn_total}u) break;\n\
                 {pad1}    const uint32_t _r = _mn / {n}u, _c = _mn % {n}u;\n\
                 {pad1}    for (uint32_t _kk = 0u; _kk < {k}u; ++_kk) {{\n\
                 {pad1}        {acc}[_ei] = fmaf({}, {}, {acc}[_ei]);\n\
                 {pad1}    }}\n\
                 {pad1}}}",
                a_f32("_r", "_kk"),
                b_f32("_c", "_kk"),
            );
        }
        let _ = writeln!(out, "{pad}}}");
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Emits CUDA PTX ldmatrix + m16n8k16 / FP8 m16n8k32 MMA accum and scalar fallback."
    )]
    fn emit_mma_accum_cuda(
        &self,
        out: &mut String,
        ma: &MmaAccumOp,
        acc: &str,
        a_buf: &str,
        b_buf: &str,
        m: u32,
        n: u32,
        k: u32,
        use_2x2: bool,
        pad1: &str,
        a_f32: &impl Fn(&str, &str) -> String,
        b_f32: &impl Fn(&str, &str) -> String,
    ) {
        let (tiles_m, tiles_n) = (m / 16, n / 16);
        let total_tiles = tiles_m * tiles_n;
        let num_warps = (self.block_threads / 32).max(1);
        let tiles_per_warp = total_tiles.div_ceil(num_warps).max(1);
        let (stiles_m, stiles_n) = (tiles_m / 2, tiles_n / 2);
        let super_tiles = stiles_m * stiles_n;
        let super_per_warp = super_tiles.div_ceil(num_warps).max(1);

        let can_b16 = ((ma.a_ty == ScalarType::Bf16 && ma.b_ty == ScalarType::Bf16)
            || (ma.a_ty == ScalarType::F16 && ma.b_ty == ScalarType::F16))
            && k.is_multiple_of(16);
        let can_fp8 = ma.a_ty == ScalarType::Fp8E4m3
            && ma.b_ty == ScalarType::Fp8E4m3
            && k.is_multiple_of(32);

        let _ = writeln!(
            out,
            "{pad1}const uint32_t _warp = _tid >> 5u, _lane = _tid & 31u, _nw = _nt >> 5u;\n\
             {pad1}const uint32_t _gid = _lane >> 2u, _t4 = _lane & 3u;"
        );

        if can_b16 {
            let ptx_ty = if ma.a_ty == ScalarType::F16 {
                "f16"
            } else {
                "bf16"
            };
            let ldm_ok = crate::dsl::block_opt::swizzle_compatible_with_16b(ma.a_swizzle, 2)
                && crate::dsl::block_opt::swizzle_compatible_with_16b(ma.b_swizzle, 2);
            let ldm_a = c_swizzle_offset(ma.a_swizzle, "_lr", "_lc", "_a_st");
            let ldm_b = c_swizzle_offset(ma.b_swizzle, "_lr", "_lc", "_b_st");
            let fa = |r: &str, kk: &str| {
                format!(
                    "_a_u16[_a_off + {}]",
                    c_swizzle_offset(ma.a_swizzle, r, kk, "_a_st")
                )
            };
            let fb = |c: &str, kk: &str| {
                let rel = if ma.b_transposed {
                    c_swizzle_offset(ma.b_swizzle, c, kk, "_b_st")
                } else {
                    c_swizzle_offset(ma.b_swizzle, kk, c, "_b_st")
                };
                format!("_b_u16[_b_off + {rel}]")
            };
            let ldm_b_inst = if ma.b_transposed {
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
            } else {
                "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %2, %1, %3}, [%4];"
            };
            let _ = writeln!(
                out,
                "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n\
                 {pad1}const uint16_t* _a_u16 = reinterpret_cast<const uint16_t*>({a_buf});\n\
                 {pad1}const uint16_t* _b_u16 = reinterpret_cast<const uint16_t*>({b_buf});\n\
                 {pad1}const bool _use_ldm = {ldm_ok} && ((_a_off & 7u) == 0u) && ((_a_st & 7u) == 0u) && ((_b_off & 7u) == 0u) && ((_b_st & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(_a_u16) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(_b_u16) & 15u) == 0u);\n\
                 {pad1}auto _load_a_frag = [&](uint32_t _tm_row, uint32_t _ks, uint32_t& _a0, uint32_t& _a1, uint32_t& _a2, uint32_t& _a3) {{\n\
                 {pad1}    if (_use_ldm) {{\n\
                 {pad1}        const uint32_t _lr = _tm_row + (_lane & 15u), _lc = _ks + ((_lane >> 4u) << 3u);\n\
                 {pad1}        const uint32_t _sa = static_cast<uint32_t>(__cvta_generic_to_shared(&_a_u16[_a_off + {ldm_a}]));\n\
                 {pad1}        asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%0, %1, %2, %3}}, [%4];\" : \"=r\"(_a0), \"=r\"(_a1), \"=r\"(_a2), \"=r\"(_a3) : \"r\"(_sa));\n\
                 {pad1}    }} else {{\n\
                 {pad1}        const uint32_t _r0 = _tm_row + _gid, _r1 = _tm_row + 8u + _gid;\n\
                 {pad1}        const uint32_t _k0 = _ks + _t4 * 2u, _k1 = _k0 + 1u, _k2 = _ks + 8u + _t4 * 2u, _k3 = _k2 + 1u;\n\
                 {pad1}        _a0 = static_cast<uint32_t>({a00}) | (static_cast<uint32_t>({a01}) << 16u);\n\
                 {pad1}        _a1 = static_cast<uint32_t>({a10}) | (static_cast<uint32_t>({a11}) << 16u);\n\
                 {pad1}        _a2 = static_cast<uint32_t>({a02}) | (static_cast<uint32_t>({a03}) << 16u);\n\
                 {pad1}        _a3 = static_cast<uint32_t>({a12}) | (static_cast<uint32_t>({a13}) << 16u);\n\
                 {pad1}    }}\n\
                 {pad1}}};\n\
                 {pad1}auto _load_b_frag = [&](uint32_t _tn_col, uint32_t _ks, uint32_t& _bl0, uint32_t& _br0, uint32_t& _bl1, uint32_t& _br1) {{\n\
                 {pad1}    if (_use_ldm) {{\n\
                 {pad1}        const uint32_t _lr = {ldm_b_lr}, _lc = {ldm_b_lc};\n\
                 {pad1}        const uint32_t _sb = static_cast<uint32_t>(__cvta_generic_to_shared(&_b_u16[_b_off + {ldm_b}]));\n\
                 {pad1}        asm volatile(\"{ldm_b_inst}\" : \"=r\"(_bl0), \"=r\"(_br0), \"=r\"(_bl1), \"=r\"(_br1) : \"r\"(_sb));\n\
                 {pad1}    }} else {{\n\
                 {pad1}        const uint32_t _bl = _tn_col + _gid, _br = _tn_col + 8u + _gid;\n\
                 {pad1}        const uint32_t _k0 = _ks + _t4 * 2u, _k1 = _k0 + 1u, _k2 = _ks + 8u + _t4 * 2u, _k3 = _k2 + 1u;\n\
                 {pad1}        _bl0 = static_cast<uint32_t>({bl0}) | (static_cast<uint32_t>({bl1}) << 16u);\n\
                 {pad1}        _bl1 = static_cast<uint32_t>({bl2}) | (static_cast<uint32_t>({bl3}) << 16u);\n\
                 {pad1}        _br0 = static_cast<uint32_t>({br0}) | (static_cast<uint32_t>({br1}) << 16u);\n\
                 {pad1}        _br1 = static_cast<uint32_t>({br2}) | (static_cast<uint32_t>({br3}) << 16u);\n\
                 {pad1}    }}\n\
                 {pad1}}};\n\
                 {pad1}auto _mma_16x16 = [&](uint32_t _base, uint32_t _a0, uint32_t _a1, uint32_t _a2, uint32_t _a3, uint32_t _bl0, uint32_t _br0, uint32_t _bl1, uint32_t _br1) {{\n\
                 {pad1}    asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.{ptx_ty}.{ptx_ty}.f32 {{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\" : \"+f\"({acc}[_base + 0u]), \"+f\"({acc}[_base + 1u]), \"+f\"({acc}[_base + 2u]), \"+f\"({acc}[_base + 3u]) : \"r\"(_a0), \"r\"(_a1), \"r\"(_a2), \"r\"(_a3), \"r\"(_bl0), \"r\"(_bl1));\n\
                 {pad1}    asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.{ptx_ty}.{ptx_ty}.f32 {{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\" : \"+f\"({acc}[_base + 4u]), \"+f\"({acc}[_base + 5u]), \"+f\"({acc}[_base + 6u]), \"+f\"({acc}[_base + 7u]) : \"r\"(_a0), \"r\"(_a1), \"r\"(_a2), \"r\"(_a3), \"r\"(_br0), \"r\"(_br1));\n\
                 {pad1}}};",
                ldm_b_lr = if ma.b_transposed {
                    "_tn_col + (_lane & 15u)"
                } else {
                    "_ks + (_lane & 15u)"
                },
                ldm_b_lc = if ma.b_transposed {
                    "_ks + ((_lane >> 4u) << 3u)"
                } else {
                    "_tn_col + ((_lane >> 4u) << 3u)"
                },
                a00 = fa("_r0", "_k0"),
                a01 = fa("_r0", "_k1"),
                a10 = fa("_r1", "_k0"),
                a11 = fa("_r1", "_k1"),
                a02 = fa("_r0", "_k2"),
                a03 = fa("_r0", "_k3"),
                a12 = fa("_r1", "_k2"),
                a13 = fa("_r1", "_k3"),
                bl0 = fb("_bl", "_k0"),
                bl1 = fb("_bl", "_k1"),
                bl2 = fb("_bl", "_k2"),
                bl3 = fb("_bl", "_k3"),
                br0 = fb("_br", "_k0"),
                br1 = fb("_br", "_k1"),
                br2 = fb("_br", "_k2"),
                br3 = fb("_br", "_k3"),
            );
            if use_2x2 {
                let _ = writeln!(
                    out,
                    "{pad1}for (uint32_t _si = 0u; _si < {super_per_warp}u; ++_si) {{\n\
                     {pad1}    const uint32_t _stile = _warp + _si * _nw; if (_stile >= {super_tiles}u) break;\n\
                     {pad1}    const uint32_t _tm0 = (_stile / {stiles_n}u) * 32u, _tn0 = (_stile % {stiles_n}u) * 32u, _sbase = _si * 32u;\n\
                     {pad1}    #pragma unroll\n\
                     {pad1}    for (uint32_t _ks = 0u; _ks < {k}u; _ks += 16u) {{\n\
                     {pad1}        uint32_t _a00, _a01, _a02, _a03, _a10, _a11, _a12, _a13, _b0l0, _b0r0, _b0l1, _b0r1, _b1l0, _b1r0, _b1l1, _b1r1;\n\
                     {pad1}        _load_a_frag(_tm0, _ks, _a00, _a01, _a02, _a03); _load_a_frag(_tm0 + 16u, _ks, _a10, _a11, _a12, _a13);\n\
                     {pad1}        _load_b_frag(_tn0, _ks, _b0l0, _b0r0, _b0l1, _b0r1); _load_b_frag(_tn0 + 16u, _ks, _b1l0, _b1r0, _b1l1, _b1r1);\n\
                     {pad1}        _mma_16x16(_sbase + 0u, _a00, _a01, _a02, _a03, _b0l0, _b0r0, _b0l1, _b0r1);\n\
                     {pad1}        _mma_16x16(_sbase + 8u, _a00, _a01, _a02, _a03, _b1l0, _b1r0, _b1l1, _b1r1);\n\
                     {pad1}        _mma_16x16(_sbase + 16u, _a10, _a11, _a12, _a13, _b0l0, _b0r0, _b0l1, _b0r1);\n\
                     {pad1}        _mma_16x16(_sbase + 24u, _a10, _a11, _a12, _a13, _b1l0, _b1r0, _b1l1, _b1r1);\n\
                     {pad1}    }}\n\
                     {pad1}}}\n#else"
                );
            } else {
                let _ = writeln!(
                    out,
                    "{pad1}for (uint32_t _ti = 0u; _ti < {tiles_per_warp}u; ++_ti) {{\n\
                     {pad1}    const uint32_t _tile = _warp + _ti * _nw; if (_tile >= {total_tiles}u) break;\n\
                     {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u, _tn = (_tile % {tiles_n}u) * 16u, _base = _ti * 8u;\n\
                     {pad1}    #pragma unroll\n\
                     {pad1}    for (uint32_t _ks = 0u; _ks < {k}u; _ks += 16u) {{\n\
                     {pad1}        uint32_t _a0, _a1, _a2, _a3, _bl0, _br0, _bl1, _br1;\n\
                     {pad1}        _load_a_frag(_tm, _ks, _a0, _a1, _a2, _a3); _load_b_frag(_tn, _ks, _bl0, _br0, _bl1, _br1);\n\
                     {pad1}        _mma_16x16(_base, _a0, _a1, _a2, _a3, _bl0, _br0, _bl1, _br1);\n\
                     {pad1}    }}\n\
                     {pad1}}}\n#else"
                );
            }
        } else if can_fp8 {
            let fa = |r: &str, kk: &str| {
                format!(
                    "static_cast<uint32_t>(_a_u8[_a_off + {}])",
                    c_swizzle_offset(ma.a_swizzle, r, kk, "_a_st")
                )
            };
            let fb = |c: &str, kk: &str| {
                let rel = if ma.b_transposed {
                    c_swizzle_offset(ma.b_swizzle, c, kk, "_b_st")
                } else {
                    c_swizzle_offset(ma.b_swizzle, kk, c, "_b_st")
                };
                format!("static_cast<uint32_t>(_b_u8[_b_off + {rel}])")
            };
            let _ = writeln!(
                out,
                "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890\n\
                 {pad1}const uint8_t* _a_u8 = reinterpret_cast<const uint8_t*>({a_buf});\n\
                 {pad1}const uint8_t* _b_u8 = reinterpret_cast<const uint8_t*>({b_buf});\n\
                 {pad1}auto _pack_a4 = [&](uint32_t _r, uint32_t _k0) -> uint32_t {{ const uint32_t _k1 = _k0 + 1u, _k2 = _k0 + 2u, _k3 = _k0 + 3u; return {a0} | ({a1} << 8u) | ({a2} << 16u) | ({a3} << 24u); }};\n\
                 {pad1}auto _pack_b4 = [&](uint32_t _c, uint32_t _k0) -> uint32_t {{ const uint32_t _k1 = _k0 + 1u, _k2 = _k0 + 2u, _k3 = _k0 + 3u; return {b0} | ({b1} << 8u) | ({b2} << 16u) | ({b3} << 24u); }};\n\
                 {pad1}auto _mma_fp8_16x16 = [&](uint32_t _base, uint32_t _a0, uint32_t _a1, uint32_t _a2, uint32_t _a3, uint32_t _bl0, uint32_t _br0, uint32_t _bl1, uint32_t _br1) {{\n\
                 {pad1}    asm volatile(\"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\" : \"+f\"({acc}[_base + 0u]), \"+f\"({acc}[_base + 1u]), \"+f\"({acc}[_base + 2u]), \"+f\"({acc}[_base + 3u]) : \"r\"(_a0), \"r\"(_a1), \"r\"(_a2), \"r\"(_a3), \"r\"(_bl0), \"r\"(_bl1));\n\
                 {pad1}    asm volatile(\"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\" : \"+f\"({acc}[_base + 4u]), \"+f\"({acc}[_base + 5u]), \"+f\"({acc}[_base + 6u]), \"+f\"({acc}[_base + 7u]) : \"r\"(_a0), \"r\"(_a1), \"r\"(_a2), \"r\"(_a3), \"r\"(_br0), \"r\"(_br1));\n\
                 {pad1}}};",
                a0 = fa("_r", "_k0"),
                a1 = fa("_r", "_k1"),
                a2 = fa("_r", "_k2"),
                a3 = fa("_r", "_k3"),
                b0 = fb("_c", "_k0"),
                b1 = fb("_c", "_k1"),
                b2 = fb("_c", "_k2"),
                b3 = fb("_c", "_k3"),
            );
            if use_2x2 {
                let _ = writeln!(
                    out,
                    "{pad1}for (uint32_t _si = 0u; _si < {super_per_warp}u; ++_si) {{\n\
                     {pad1}    const uint32_t _stile = _warp + _si * _nw; if (_stile >= {super_tiles}u) break;\n\
                     {pad1}    const uint32_t _tm0 = (_stile / {stiles_n}u) * 32u, _tn0 = (_stile % {stiles_n}u) * 32u, _sbase = _si * 32u;\n\
                     {pad1}    #pragma unroll\n\
                     {pad1}    for (uint32_t _ks = 0u; _ks < {k}u; _ks += 32u) {{\n\
                     {pad1}        const uint32_t _kl = _ks + _t4 * 4u, _kh = _kl + 16u;\n\
                     {pad1}        const uint32_t _a00 = _pack_a4(_tm0 + _gid, _kl), _a01 = _pack_a4(_tm0 + 8u + _gid, _kl), _a02 = _pack_a4(_tm0 + _gid, _kh), _a03 = _pack_a4(_tm0 + 8u + _gid, _kh);\n\
                     {pad1}        const uint32_t _a10 = _pack_a4(_tm0 + 16u + _gid, _kl), _a11 = _pack_a4(_tm0 + 24u + _gid, _kl), _a12 = _pack_a4(_tm0 + 16u + _gid, _kh), _a13 = _pack_a4(_tm0 + 24u + _gid, _kh);\n\
                     {pad1}        const uint32_t _b0l0 = _pack_b4(_tn0 + _gid, _kl), _b0r0 = _pack_b4(_tn0 + 8u + _gid, _kl), _b0l1 = _pack_b4(_tn0 + _gid, _kh), _b0r1 = _pack_b4(_tn0 + 8u + _gid, _kh);\n\
                     {pad1}        const uint32_t _b1l0 = _pack_b4(_tn0 + 16u + _gid, _kl), _b1r0 = _pack_b4(_tn0 + 24u + _gid, _kl), _b1l1 = _pack_b4(_tn0 + 16u + _gid, _kh), _b1r1 = _pack_b4(_tn0 + 24u + _gid, _kh);\n\
                     {pad1}        _mma_fp8_16x16(_sbase + 0u, _a00, _a01, _a02, _a03, _b0l0, _b0r0, _b0l1, _b0r1);\n\
                     {pad1}        _mma_fp8_16x16(_sbase + 8u, _a00, _a01, _a02, _a03, _b1l0, _b1r0, _b1l1, _b1r1);\n\
                     {pad1}        _mma_fp8_16x16(_sbase + 16u, _a10, _a11, _a12, _a13, _b0l0, _b0r0, _b0l1, _b0r1);\n\
                     {pad1}        _mma_fp8_16x16(_sbase + 24u, _a10, _a11, _a12, _a13, _b1l0, _b1r0, _b1l1, _b1r1);\n\
                     {pad1}    }}\n\
                     {pad1}}}\n#else"
                );
            } else {
                let _ = writeln!(
                    out,
                    "{pad1}for (uint32_t _ti = 0u; _ti < {tiles_per_warp}u; ++_ti) {{\n\
                     {pad1}    const uint32_t _tile = _warp + _ti * _nw; if (_tile >= {total_tiles}u) break;\n\
                     {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u, _tn = (_tile % {tiles_n}u) * 16u, _base = _ti * 8u;\n\
                     {pad1}    #pragma unroll\n\
                     {pad1}    for (uint32_t _ks = 0u; _ks < {k}u; _ks += 32u) {{\n\
                     {pad1}        const uint32_t _kl = _ks + _t4 * 4u, _kh = _kl + 16u;\n\
                     {pad1}        _mma_fp8_16x16(_base, _pack_a4(_tm + _gid, _kl), _pack_a4(_tm + 8u + _gid, _kl), _pack_a4(_tm + _gid, _kh), _pack_a4(_tm + 8u + _gid, _kh), _pack_b4(_tn + _gid, _kl), _pack_b4(_tn + 8u + _gid, _kl), _pack_b4(_tn + _gid, _kh), _pack_b4(_tn + 8u + _gid, _kh));\n\
                     {pad1}    }}\n\
                     {pad1}}}\n#else"
                );
            }
        }

        let inner_body = format!(
            "const uint32_t _r0 = _tm + _gid, _r1 = _tm + 8u + _gid;\n\
             {pad1}        const uint32_t _cl0 = _tn + _t4 * 2u, _cl1 = _cl0 + 1u, _cr0 = _tn + 8u + _t4 * 2u, _cr1 = _cr0 + 1u;\n\
             {pad1}        for (uint32_t _kk = 0u; _kk < {k}u; ++_kk) {{\n\
             {pad1}            const float _va0 = {}, _va1 = {}, _vbl0 = {}, _vbl1 = {}, _vbr0 = {}, _vbr1 = {};\n\
             {pad1}            {acc}[_base + 0u] = fmaf(_va0, _vbl0, {acc}[_base + 0u]); {acc}[_base + 1u] = fmaf(_va0, _vbl1, {acc}[_base + 1u]);\n\
             {pad1}            {acc}[_base + 2u] = fmaf(_va1, _vbl0, {acc}[_base + 2u]); {acc}[_base + 3u] = fmaf(_va1, _vbl1, {acc}[_base + 3u]);\n\
             {pad1}            {acc}[_base + 4u] = fmaf(_va0, _vbr0, {acc}[_base + 4u]); {acc}[_base + 5u] = fmaf(_va0, _vbr1, {acc}[_base + 5u]);\n\
             {pad1}            {acc}[_base + 6u] = fmaf(_va1, _vbr0, {acc}[_base + 6u]); {acc}[_base + 7u] = fmaf(_va1, _vbr1, {acc}[_base + 7u]);\n\
             {pad1}        }}",
            a_f32("_r0", "_kk"),
            a_f32("_r1", "_kk"),
            b_f32("_cl0", "_kk"),
            b_f32("_cl1", "_kk"),
            b_f32("_cr0", "_kk"),
            b_f32("_cr1", "_kk"),
        );
        if use_2x2 {
            let _ = writeln!(
                out,
                "{pad1}for (uint32_t _si = 0u; _si < {super_per_warp}u; ++_si) {{\n\
                 {pad1}    const uint32_t _stile = _warp + _si * _nw; if (_stile >= {super_tiles}u) break;\n\
                 {pad1}    const uint32_t _tm0 = (_stile / {stiles_n}u) * 32u, _tn0 = (_stile % {stiles_n}u) * 32u;\n\
                 {pad1}    for (uint32_t _sub = 0u; _sub < 4u; ++_sub) {{\n\
                 {pad1}        const uint32_t _tm = _tm0 + ((_sub >> 1u) * 16u), _tn = _tn0 + ((_sub & 1u) * 16u), _base = _si * 32u + _sub * 8u;\n\
                 {pad1}        {inner_body}\n\
                 {pad1}    }}\n\
                 {pad1}}}"
            );
        } else {
            let _ = writeln!(
                out,
                "{pad1}for (uint32_t _ti = 0u; _ti < {tiles_per_warp}u; ++_ti) {{\n\
                 {pad1}    const uint32_t _tile = _warp + _ti * _nw; if (_tile >= {total_tiles}u) break;\n\
                 {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u, _tn = (_tile % {tiles_n}u) * 16u, _base = _ti * 8u;\n\
                 {pad1}    {inner_body}\n\
                 {pad1}}}"
            );
        }
        if can_b16 || can_fp8 {
            let _ = writeln!(out, "#endif");
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Emits RDNA 4 gfx12 BF16/F16/FP8 WMMA accum with paired-K unroll and scalar fallback."
    )]
    fn emit_mma_accum_rocm(
        &self,
        out: &mut String,
        ma: &MmaAccumOp,
        acc: &str,
        a_buf: &str,
        b_buf: &str,
        m: u32,
        n: u32,
        k: u32,
        use_2x2: bool,
        pad1: &str,
        a_f32: &impl Fn(&str, &str) -> String,
        b_f32: &impl Fn(&str, &str) -> String,
    ) {
        let (tiles_m, tiles_n) = (m / 16, n / 16);
        let total_tiles = tiles_m * tiles_n;
        let num_warps = (self.block_threads / 32).max(1);
        let tiles_per_warp = total_tiles.div_ceil(num_warps).max(1);
        let stiles_n = tiles_n / 2;
        let super_tiles = (tiles_m / 2) * stiles_n;
        let super_per_warp = super_tiles.div_ceil(num_warps).max(1);
        let is_fp8 = ma.a_ty == ScalarType::Fp8E4m3 && ma.b_ty == ScalarType::Fp8E4m3;
        let can_wmma = (((ma.a_ty == ScalarType::Bf16 && ma.b_ty == ScalarType::Bf16)
            || (ma.a_ty == ScalarType::F16 && ma.b_ty == ScalarType::F16))
            || is_fp8)
            && k.is_multiple_of(16);
        let paired_k = k.is_multiple_of(32);

        let _ = writeln!(
            out,
            "{pad1}const uint32_t _warp = _tid >> 5u, _lane = _tid & 31u, _nw = _nt >> 5u;\n\
             {pad1}const uint32_t _l_idx = _lane & 15u, _l_half = _lane >> 4u;"
        );
        if can_wmma {
            let (wmma_vec_ty, wmma_call) = if is_fp8 {
                ("laminar_rocm::int32x2_t", "laminar_rocm::wmma_fp8_16x16x16")
            } else if ma.a_ty == ScalarType::F16 {
                (
                    "laminar_rocm::float16x8_t",
                    "laminar_rocm::wmma_f16_16x16x16",
                )
            } else {
                (
                    "laminar_rocm::int16x8_t",
                    "laminar_rocm::wmma_bf16_16x16x16",
                )
            };
            let a_rel = c_swizzle_offset(ma.a_swizzle, "_ar", "_kk", "_a_st");
            let b_rel = if ma.b_transposed {
                c_swizzle_offset(ma.b_swizzle, "_bc", "_kk", "_b_st")
            } else {
                c_swizzle_offset(ma.b_swizzle, "_kk", "_bc", "_b_st")
            };
            let _ = writeln!(
                out,
                "#if defined(__gfx1201__) || defined(__gfx1200__) || defined(__gfx12__)"
            );
            if is_fp8 {
                for (fn_name, idx_var, buf, off, rel) in [
                    ("_load_a_wmma", "_ar", a_buf, "_a_off", &a_rel),
                    ("_load_b_wmma", "_bc", b_buf, "_b_off", &b_rel),
                ] {
                    let _ = writeln!(
                        out,
                        "{pad1}auto {fn_name} = [&](uint32_t _base_i, uint32_t _ks) -> {wmma_vec_ty} {{\n\
                         {pad1}    {wmma_vec_ty} _r; const uint32_t {idx_var} = _base_i + _l_idx;\n\
                         {pad1}    #pragma unroll\n\
                         {pad1}    for (uint32_t _w = 0u; _w < 2u; ++_w) {{\n\
                         {pad1}        uint32_t _pk = 0u;\n\
                         {pad1}        #pragma unroll\n\
                         {pad1}        for (uint32_t _b = 0u; _b < 4u; ++_b) {{ const uint32_t _kk = _ks + _l_half * 8u + _w * 4u + _b; _pk |= static_cast<uint32_t>({buf}[{off} + {rel}]) << (_b * 8u); }}\n\
                         {pad1}        _r[_w] = static_cast<int32_t>(_pk);\n\
                         {pad1}    }}\n\
                         {pad1}    return _r;\n\
                         {pad1}}};"
                    );
                }
            } else {
                let conv = if ma.a_ty == ScalarType::F16 {
                    "laminar_rocm::u16_to_f16_bits"
                } else {
                    "static_cast<short>"
                };
                for (fn_name, idx_var, buf, off, rel) in [
                    ("_load_a_wmma", "_ar", a_buf, "_a_off", &a_rel),
                    ("_load_b_wmma", "_bc", b_buf, "_b_off", &b_rel),
                ] {
                    let _ = writeln!(
                        out,
                        "{pad1}auto {fn_name} = [&](uint32_t _base_i, uint32_t _ks) -> {wmma_vec_ty} {{\n\
                         {pad1}    {wmma_vec_ty} _r; const uint32_t {idx_var} = _base_i + _l_idx;\n\
                         {pad1}    #pragma unroll\n\
                         {pad1}    for (uint32_t _j = 0u; _j < 8u; ++_j) {{ const uint32_t _kk = _ks + _l_half * 8u + _j; _r[_j] = {conv}({buf}[{off} + {rel}]); }}\n\
                         {pad1}    return _r;\n\
                         {pad1}}};"
                    );
                }
            }
            let (k_step, stages): (u32, &[u32]) =
                if paired_k { (32, &[0, 16]) } else { (16, &[0]) };
            if use_2x2 {
                let _ = writeln!(
                    out,
                    "{pad1}for (uint32_t _si = 0u; _si < {super_per_warp}u; ++_si) {{\n\
                     {pad1}    const uint32_t _stile = _warp + _si * _nw; if (_stile >= {super_tiles}u) break;\n\
                     {pad1}    const uint32_t _tm0 = (_stile / {stiles_n}u) * 32u, _tn0 = (_stile % {stiles_n}u) * 32u, _sb = _si * 4u;\n\
                     {pad1}    #pragma unroll\n\
                     {pad1}    for (uint32_t _ks = 0u; _ks < {k}u; _ks += {k_step}u) {{"
                );
                for &dk in stages {
                    let ke = if dk == 0 {
                        "_ks".to_owned()
                    } else {
                        format!("_ks + {dk}u")
                    };
                    let _ = writeln!(
                        out,
                        "{pad1}        {{ const {wmma_vec_ty} _ra0 = _load_a_wmma(_tm0, {ke}), _ra1 = _load_a_wmma(_tm0 + 16u, {ke}), _rb0 = _load_b_wmma(_tn0, {ke}), _rb1 = _load_b_wmma(_tn0 + 16u, {ke});\n\
                         {pad1}          {acc}[_sb + 0u] = {wmma_call}(_ra0, _rb0, {acc}[_sb + 0u]); {acc}[_sb + 1u] = {wmma_call}(_ra0, _rb1, {acc}[_sb + 1u]);\n\
                         {pad1}          {acc}[_sb + 2u] = {wmma_call}(_ra1, _rb0, {acc}[_sb + 2u]); {acc}[_sb + 3u] = {wmma_call}(_ra1, _rb1, {acc}[_sb + 3u]); }}"
                    );
                }
                let _ = writeln!(out, "{pad1}    }}\n{pad1}}}\n#else");
            } else {
                let _ = writeln!(
                    out,
                    "{pad1}for (uint32_t _ti = 0u; _ti < {tiles_per_warp}u; ++_ti) {{\n\
                     {pad1}    const uint32_t _tile = _warp + _ti * _nw; if (_tile >= {total_tiles}u) break;\n\
                     {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u, _tn = (_tile % {tiles_n}u) * 16u;\n\
                     {pad1}    #pragma unroll\n\
                     {pad1}    for (uint32_t _ks = 0u; _ks < {k}u; _ks += {k_step}u) {{"
                );
                for &dk in stages {
                    let ke = if dk == 0 {
                        "_ks".to_owned()
                    } else {
                        format!("_ks + {dk}u")
                    };
                    let _ = writeln!(
                        out,
                        "{pad1}        {{ const {wmma_vec_ty} _ra = _load_a_wmma(_tm, {ke}), _rb = _load_b_wmma(_tn, {ke}); {acc}[_ti] = {wmma_call}(_ra, _rb, {acc}[_ti]); }}"
                    );
                }
                let _ = writeln!(out, "{pad1}    }}\n{pad1}}}\n#else");
            }
        }

        let ae = a_f32("_r", "_kk");
        let be = b_f32("_c", "_kk");
        if use_2x2 {
            let _ = writeln!(
                out,
                "{pad1}for (uint32_t _si = 0u; _si < {super_per_warp}u; ++_si) {{\n\
                 {pad1}    const uint32_t _stile = _warp + _si * _nw; if (_stile >= {super_tiles}u) break;\n\
                 {pad1}    const uint32_t _tm0 = (_stile / {stiles_n}u) * 32u, _tn0 = (_stile % {stiles_n}u) * 32u;\n\
                 {pad1}    for (uint32_t _sub = 0u; _sub < 4u; ++_sub) {{\n\
                 {pad1}        const uint32_t _tm = _tm0 + ((_sub >> 1u) * 16u), _tn = _tn0 + ((_sub & 1u) * 16u), _c = _tn + _l_idx, _slot = _si * 4u + _sub;\n\
                 {pad1}        #pragma unroll\n\
                 {pad1}        for (uint32_t _i = 0u; _i < 8u; ++_i) {{ const uint32_t _r = _tm + _l_half * 8u + _i; float _sum = {acc}[_slot][_i]; for (uint32_t _kk = 0u; _kk < {k}u; ++_kk) _sum = fmaf({ae}, {be}, _sum); {acc}[_slot][_i] = _sum; }}\n\
                 {pad1}    }}\n\
                 {pad1}}}"
            );
        } else {
            let _ = writeln!(
                out,
                "{pad1}for (uint32_t _ti = 0u; _ti < {tiles_per_warp}u; ++_ti) {{\n\
                 {pad1}    const uint32_t _tile = _warp + _ti * _nw; if (_tile >= {total_tiles}u) break;\n\
                 {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u, _tn = (_tile % {tiles_n}u) * 16u, _c = _tn + _l_idx;\n\
                 {pad1}    #pragma unroll\n\
                 {pad1}    for (uint32_t _i = 0u; _i < 8u; ++_i) {{ const uint32_t _r = _tm + _l_half * 8u + _i; float _sum = {acc}[_ti][_i]; for (uint32_t _kk = 0u; _kk < {k}u; ++_kk) _sum = fmaf({ae}, {be}, _sum); {acc}[_ti][_i] = _sum; }}\n\
                 {pad1}}}"
            );
        }
        if can_wmma {
            let _ = writeln!(out, "#endif");
        }
    }

    pub(super) fn emit_frag_store(&mut self, out: &mut String, fs: &FragStoreOp, indent: usize) {
        let pad = "    ".repeat(indent);
        if let Some(MmaTailGuard::UniformGuarded {
            guard_cond,
            tail_fallback,
        }) = &fs.guard
        {
            let g = self.emit_expr(guard_cond);
            let _ = writeln!(out, "{pad}if ({g}) {{");
            self.emit_frag_store_body(out, fs, indent + 1);
            let _ = writeln!(out, "{pad}}} else {{");
            self.emit_block_stmts(out, tail_fallback, indent + 1);
            let _ = writeln!(out, "{pad}}}");
        } else {
            self.emit_frag_store_body(out, fs, indent);
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Emits CUDA/ROCm FragStore body across WMMA, RDNA4, and scalar fallback layouts."
    )]
    fn emit_frag_store_body(&self, out: &mut String, fs: &FragStoreOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let src = self.dialect.safe_ident(&fs.src);
        let dst = self.dialect.safe_ident(&fs.dst_buf);
        let dst_off = self.emit_expr(&fs.dst_offset);
        let dst_st = self.emit_expr(&fs.dst_stride);
        let (m, n) = (u32::from(fs.m), u32::from(fs.n));
        let rlim = fs
            .row_limit
            .as_ref()
            .map_or_else(|| format!("{m}u"), |e| self.emit_expr(e));
        let clim = fs
            .col_limit
            .as_ref()
            .map_or_else(|| format!("{n}u"), |e| self.emit_expr(e));
        let (use_hw, use_2x2) = self
            .frag_info
            .get(&fs.src)
            .map_or((false, false), |i| (i.3, i.4));

        let _ = writeln!(
            out,
            "{pad}// FragStore `{}` ({m}x{n}, src={} -> dst={})\n\
             {pad}{{\n\
             {pad1}const uint32_t _tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;\n\
             {pad1}const uint32_t _nt = blockDim.x * blockDim.y * blockDim.z;\n\
             {pad1}const size_t _dst_off = static_cast<size_t>({dst_off});\n\
             {pad1}const uint32_t _dst_st = static_cast<uint32_t>({dst_st});\n\
             {pad1}const uint32_t _rlim = min(static_cast<uint32_t>({rlim}), {m}u), _clim = min(static_cast<uint32_t>({clim}), {n}u);",
            fs.label, fs.src, fs.dst_buf
        );
        if use_hw {
            let (tiles_m, tiles_n) = (m / 16, n / 16);
            let num_warps = (self.block_threads / 32).max(1);
            let _ = writeln!(
                out,
                "{pad1}const uint32_t _warp = _tid >> 5u, _lane = _tid & 31u, _nw = _nt >> 5u;"
            );
            match self.dialect {
                GpuCppDialect::Cuda { .. } => {
                    let _ = writeln!(
                        out,
                        "{pad1}const uint32_t _gid = _lane >> 2u, _t4 = _lane & 3u;"
                    );
                    let coords = [
                        ("0u", "_r0", "_cl0"),
                        ("1u", "_r0", "_cl1"),
                        ("2u", "_r1", "_cl0"),
                        ("3u", "_r1", "_cl1"),
                        ("4u", "_r0", "_cr0"),
                        ("5u", "_r0", "_cr1"),
                        ("6u", "_r1", "_cr0"),
                        ("7u", "_r1", "_cr1"),
                    ];
                    let mut stores = String::new();
                    for (slot, rv, cv) in coords {
                        let sv = self
                            .dialect
                            .f32_to_elem(fs.dst_ty, &format!("{src}[_base + {slot}]"));
                        let _ = writeln!(
                            stores,
                            "{pad1}        if ({rv} < _rlim && {cv} < _clim) {dst}[_dst_off + static_cast<size_t>({rv}) * static_cast<size_t>(_dst_st) + static_cast<size_t>({cv})] = {sv};"
                        );
                    }
                    if use_2x2 {
                        let (stiles_n, super_tiles) = (tiles_n / 2, (tiles_m / 2) * (tiles_n / 2));
                        let super_per_warp = super_tiles.div_ceil(num_warps).max(1);
                        let _ = writeln!(
                            out,
                            "{pad1}for (uint32_t _si = 0u; _si < {super_per_warp}u; ++_si) {{\n\
                             {pad1}    const uint32_t _stile = _warp + _si * _nw; if (_stile >= {super_tiles}u) break;\n\
                             {pad1}    const uint32_t _tm0 = (_stile / {stiles_n}u) * 32u, _tn0 = (_stile % {stiles_n}u) * 32u;\n\
                             {pad1}    for (uint32_t _sub = 0u; _sub < 4u; ++_sub) {{\n\
                             {pad1}        const uint32_t _tm = _tm0 + ((_sub >> 1u) * 16u), _tn = _tn0 + ((_sub & 1u) * 16u), _base = _si * 32u + _sub * 8u;\n\
                             {pad1}        const uint32_t _r0 = _tm + _gid, _r1 = _tm + 8u + _gid, _cl0 = _tn + _t4 * 2u, _cl1 = _cl0 + 1u, _cr0 = _tn + 8u + _t4 * 2u, _cr1 = _cr0 + 1u;\n\
                             {stores}{pad1}    }}\n{pad1}}}"
                        );
                    } else {
                        let total_tiles = tiles_m * tiles_n;
                        let tiles_per_warp = total_tiles.div_ceil(num_warps).max(1);
                        let _ = writeln!(
                            out,
                            "{pad1}for (uint32_t _ti = 0u; _ti < {tiles_per_warp}u; ++_ti) {{\n\
                             {pad1}    const uint32_t _tile = _warp + _ti * _nw; if (_tile >= {total_tiles}u) break;\n\
                             {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u, _tn = (_tile % {tiles_n}u) * 16u, _base = _ti * 8u;\n\
                             {pad1}    const uint32_t _r0 = _tm + _gid, _r1 = _tm + 8u + _gid, _cl0 = _tn + _t4 * 2u, _cl1 = _cl0 + 1u, _cr0 = _tn + 8u + _t4 * 2u, _cr1 = _cr0 + 1u;\n\
                             {stores}{pad1}}}"
                        );
                    }
                }
                GpuCppDialect::Rocm => {
                    let _ = writeln!(
                        out,
                        "{pad1}const uint32_t _l_idx = _lane & 15u, _l_half = _lane >> 4u;"
                    );
                    if use_2x2 {
                        let (stiles_n, super_tiles) = (tiles_n / 2, (tiles_m / 2) * (tiles_n / 2));
                        let super_per_warp = super_tiles.div_ceil(num_warps).max(1);
                        let sv = self
                            .dialect
                            .f32_to_elem(fs.dst_ty, &format!("{src}[_slot][_i]"));
                        let _ = writeln!(
                            out,
                            "{pad1}for (uint32_t _si = 0u; _si < {super_per_warp}u; ++_si) {{\n\
                             {pad1}    const uint32_t _stile = _warp + _si * _nw; if (_stile >= {super_tiles}u) break;\n\
                             {pad1}    const uint32_t _tm0 = (_stile / {stiles_n}u) * 32u, _tn0 = (_stile % {stiles_n}u) * 32u;\n\
                             {pad1}    for (uint32_t _sub = 0u; _sub < 4u; ++_sub) {{\n\
                             {pad1}        const uint32_t _tm = _tm0 + ((_sub >> 1u) * 16u), _tn = _tn0 + ((_sub & 1u) * 16u), _c = _tn + _l_idx, _slot = _si * 4u + _sub;\n\
                             {pad1}        #pragma unroll\n\
                             {pad1}        for (uint32_t _i = 0u; _i < 8u; ++_i) {{ const uint32_t _r = _tm + _l_half * 8u + _i; if (_r < _rlim && _c < _clim) {dst}[_dst_off + static_cast<size_t>(_r) * static_cast<size_t>(_dst_st) + static_cast<size_t>(_c)] = {sv}; }}\n\
                             {pad1}    }}\n{pad1}}}"
                        );
                    } else {
                        let total_tiles = tiles_m * tiles_n;
                        let tiles_per_warp = total_tiles.div_ceil(num_warps).max(1);
                        let sv = self
                            .dialect
                            .f32_to_elem(fs.dst_ty, &format!("{src}[_ti][_i]"));
                        let _ = writeln!(
                            out,
                            "{pad1}for (uint32_t _ti = 0u; _ti < {tiles_per_warp}u; ++_ti) {{\n\
                             {pad1}    const uint32_t _tile = _warp + _ti * _nw; if (_tile >= {total_tiles}u) break;\n\
                             {pad1}    const uint32_t _tm = (_tile / {tiles_n}u) * 16u, _tn = (_tile % {tiles_n}u) * 16u, _c = _tn + _l_idx;\n\
                             {pad1}    #pragma unroll\n\
                             {pad1}    for (uint32_t _i = 0u; _i < 8u; ++_i) {{ const uint32_t _r = _tm + _l_half * 8u + _i; if (_r < _rlim && _c < _clim) {dst}[_dst_off + static_cast<size_t>(_r) * static_cast<size_t>(_dst_st) + static_cast<size_t>(_c)] = {sv}; }}\n\
                             {pad1}}}"
                        );
                    }
                }
            }
        } else {
            let mn_total = m * n;
            let elems_per_thread = mn_total.div_ceil(self.block_threads.max(1)).max(1);
            let sv = self.dialect.f32_to_elem(fs.dst_ty, &format!("{src}[_ei]"));
            let _ = writeln!(
                out,
                "{pad1}for (uint32_t _ei = 0u; _ei < {elems_per_thread}u; ++_ei) {{\n\
                 {pad1}    const uint32_t _mn = _tid + _ei * _nt; if (_mn >= {mn_total}u) break;\n\
                 {pad1}    const uint32_t _r = _mn / {n}u, _c = _mn % {n}u;\n\
                 {pad1}    if (_r < _rlim && _c < _clim) {dst}[_dst_off + static_cast<size_t>(_r) * static_cast<size_t>(_dst_st) + static_cast<size_t>(_c)] = {sv};\n\
                 {pad1}}}"
            );
        }
        let _ = writeln!(out, "{pad}}}");
    }
}
