//! Scalarize vector transfers and lower asynchronous copies synchronously.
//! Memory indices count elements, while copy widths and ptradd count bytes.

use super::{BlockExpr, KTy, KeelFuncEmitter, MemSpace, ScalarType};

impl KeelFuncEmitter<'_> {
    pub(super) fn emit_assignment(&mut self, name: &str, expr: &BlockExpr) {
        if let Some(lanes) = self.slots.get(name).and_then(|slot| slot.vector_lanes) {
            self.emit_vector_store(
                MemSpace::Register,
                name,
                &BlockExpr::u32_lit(0),
                expr,
                lanes,
            );
        } else {
            let (v, ty) = self.emit_expr(expr);
            self.store_var(name, v, ty);
        }
    }

    /// A nested extraction overrides the enclosing component for its operand.
    pub(super) fn emit_component(&mut self, expr: &BlockExpr, lane: u8) -> (usize, KTy) {
        let previous = std::mem::replace(&mut self.component, lane);
        let value = self.emit_expr(expr);
        self.component = previous;
        value
    }

    fn component_addr(&mut self, base: usize, ty: KTy, lane: u8) -> usize {
        if lane == 0 {
            return base;
        }
        let offset = self.emit_iconst(KTy::I64, i64::from(lane) * i64::from(ty.byte_size()));
        self.emit_bin("ptradd", base, offset)
    }

    pub(super) fn emit_component_load(
        &mut self,
        space: MemSpace,
        buf: &str,
        index: &BlockExpr,
        elem: ScalarType,
    ) -> (usize, KTy) {
        let (base, ty, st) = self.emit_mem_addr(space, buf, index);
        let addr = self.component_addr(base, ty, self.component);
        let raw = self.fresh_val();
        self.push_inst(format!("v{raw} = load.{} v{addr}", ty.name()));
        let reg = KTy::reg_from_scalar(elem);
        (self.coerce_val(raw, ty, reg, st.is_unsigned_int()), reg)
    }

    pub(super) fn emit_vector_store(
        &mut self,
        space: MemSpace,
        buf: &str,
        index: &BlockExpr,
        expr: &BlockExpr,
        lanes: u8,
    ) {
        let (base, ty, st) = self.emit_mem_addr(space, buf, index);
        // Snapshot the entire RHS before the first store, including when a
        // nested vec_load reads the same buffer or an assignment reads itself.
        let values: Vec<_> = (0..lanes)
            .map(|lane| self.emit_component(expr, lane))
            .collect();
        for (lane, (v, vt)) in (0..lanes).zip(values) {
            let addr = self.component_addr(base, ty, lane);
            let value = self.coerce_val(v, vt, ty, st.is_unsigned_int());
            self.push_inst(format!("store v{value}, v{addr}"));
        }
    }

    pub(super) fn emit_async_copy(
        &mut self,
        dst: &str,
        dst_index: &BlockExpr,
        src: &str,
        src_index: &BlockExpr,
        bytes: usize,
    ) {
        let (src, _, _) = self.emit_mem_addr(MemSpace::Global, src, src_index);
        let (dst, _, _) = self.emit_mem_addr(MemSpace::Shared, dst, dst_index);
        // Transfer raw bits, without converting e.g. F32 data into an integer.
        let words = u8::try_from(bytes / 4).expect("verified copy width is 4, 8 or 16 bytes");
        for i in 0..words {
            let from = self.component_addr(src, KTy::I32, i);
            let to = self.component_addr(dst, KTy::I32, i);
            let raw = self.fresh_val();
            self.push_inst(format!("v{raw} = load.i32 v{from}"));
            self.push_inst(format!("store v{raw}, v{to}"));
        }
    }
}
