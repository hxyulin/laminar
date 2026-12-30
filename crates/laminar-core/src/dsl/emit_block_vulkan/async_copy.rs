//! Synchronous GLSL fallback for a global-to-workgroup transfer. A shared
//! element can occupy more GLSL storage than its logical byte width.

use super::{AsyncCopyOp, ScalarType as Ty, VulkanPrinter, glsl_safe_ident, glsl_scalar_type};
use std::{cmp::Ordering, fmt::Write as _};

impl VulkanPrinter {
    pub(super) fn emit_async_copy(&self, out: &mut String, op: &AsyncCopyOp, pad: &str) {
        let AsyncCopyOp::Copy {
            dst_shared,
            dst_index,
            src_global,
            src_index,
            bytes,
            ..
        } = op
        else {
            return;
        };
        let src = glsl_safe_ident(src_global);
        let dst = glsl_safe_ident(dst_shared);
        let si = self.emit_expr(src_index);
        let di = self.emit_expr(dst_index);
        let src_ty = self.buf_elem_tys[src_global];
        let dst_ty = self.buf_elem_tys[dst_shared];
        let sw = src_ty.byte_size();
        let dw = dst_ty.byte_size();
        if sw > 4 || dw > 4 {
            // The GLSL storage ABI has no 64-bit scalar representation.
            out.push_str("#error async_copy requires 8-, 16- or 32-bit Vulkan storage elements\n");
            return;
        }
        let _ = writeln!(out, "{pad}{{");
        let _ = writeln!(
            out,
            "{pad}    uint _lam_src = uint({si}), _lam_dst = uint({di});"
        );
        let _ = writeln!(
            out,
            "{pad}    for (uint _lam_k = 0u; _lam_k < {}u; ++_lam_k) {{",
            bytes / dw
        );
        let raw = |index: &str| {
            let load = format!("{src}[_lam_src + {index}]");
            if src_ty == Ty::F32 && !self.atomic_f32_bufs.contains(src_global) {
                format!("floatBitsToUint({load})")
            } else {
                format!("uint({load})")
            }
        };
        // Pack or split little-endian storage units, preserving float bit patterns.
        let bits = match sw.cmp(&dw) {
            Ordering::Less => {
                let n = dw / sw;
                let mask = (1u32 << (8 * sw)) - 1;
                (0..n)
                    .map(|j| {
                        let word = raw(&format!("_lam_k * {n}u + {j}u"));
                        format!("(({word} & {mask}u) << {}u)", 8 * sw * j)
                    })
                    .collect::<Vec<_>>()
                    .join(" | ")
            }
            Ordering::Greater => {
                let n = sw / dw;
                let word = raw(&format!("_lam_k / {n}u"));
                let mask = (1u32 << (8 * dw)) - 1;
                format!("({word} >> ((_lam_k % {n}u) * {}u)) & {mask}u", 8 * dw)
            }
            Ordering::Equal => raw("_lam_k"),
        };
        let cast = if self.atomic_f32_bufs.contains(dst_shared) {
            "uint"
        } else if dst_ty == Ty::F32 {
            "uintBitsToFloat"
        } else {
            glsl_scalar_type(dst_ty)
        };
        let _ = writeln!(
            out,
            "{pad}        {dst}[_lam_dst + _lam_k] = {cast}({bits});"
        );
        let _ = writeln!(out, "{pad}    }}\n{pad}}}");
    }
}
