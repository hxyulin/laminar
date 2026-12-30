//! Generate dimensions and types from a seed.
use laminar_core::{
    dsl::QuantEncoding as Q,
    lang::{DimExpr, TensorType},
};

use super::random::Random;

impl Random {
    pub fn dim(&mut self, depth: usize) -> DimExpr {
        if depth == 0 || !self.one_in(3) {
            let limits = [
                0,
                1,
                2,
                3,
                16,
                48,
                64,
                65_535,
                65_536,
                1 << 32,
                (1 << 32) - 1,
                (1 << 63) + 1,
                u64::MAX,
            ];
            return match self.below(8) {
                0 => DimExpr::Const(self.pick(&limits)),
                1 => DimExpr::Const(16),
                2 if self.one_in(12) => DimExpr::sym("Q"),
                _ => DimExpr::sym(self.pick(&["A", "B", "C", "D"])),
            };
        }
        let lhs = Box::new(self.dim(depth - 1));
        let rhs = Box::new(self.dim(depth - 1));
        match self.below(5) {
            0 => DimExpr::Add(lhs, rhs),
            1 => DimExpr::Sub(lhs, rhs),
            2 => DimExpr::Mul(lhs, rhs),
            3 => DimExpr::Div(lhs, rhs),
            _ => DimExpr::CeilDiv(lhs, rhs),
        }
    }

    pub fn encoding(&mut self) -> Q {
        if self.one_in(4) {
            return self.pick(&[Q::I32, Q::Nvfp4, Q::Mxfp8, Q::Int4G64, Q::Int4G32, Q::F64]);
        }
        self.pick(&[Q::F32, Q::F32, Q::F32, Q::Bf16])
    }

    pub fn ty(&mut self) -> TensorType {
        let rank = if self.one_in(40) {
            0
        } else {
            self.pick(&[1, 2, 2, 2, 3])
        };
        let shape = (0..rank).map(|_| self.dim(2)).collect();
        TensorType::new(shape, self.encoding())
    }
}
