//! Checks the sizes of a mixture-of-experts descriptor.

use std::{error::Error, fmt};

use super::{MoeOp, MoeRouterMode, MoeSpec};

/// The reason a mixture-of-experts descriptor is invalid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MoeIssue {
    /// A size is zero. Holds the name of the size.
    EmptySize(&'static str),
    /// The router selects too many experts.
    TopK(usize),
    /// The router mode does not support this many experts.
    Experts(usize),
}

impl fmt::Display for MoeIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySize(name) => write!(f, "moe_desc `{name}` must be > 0"),
            Self::TopK(count) => write!(
                f,
                "moe_desc `router_topk` supports `top_k <= 16` (got {count})"
            ),
            Self::Experts(count) => write!(
                f,
                "moe_desc `sigmoid_bias` router supports `num_experts <= 512` (got {count})"
            ),
        }
    }
}

impl Error for MoeIssue {}

impl MoeSpec {
    /// The names and values of the sizes, in the order of the checks.
    #[must_use]
    pub const fn sizes(&self) -> [(&'static str, usize); 4] {
        [
            ("num_experts", self.num_experts),
            ("top_k", self.top_k),
            ("hidden_dim", self.hidden_dim),
            ("intermediate_dim", self.intermediate_dim),
        ]
    }

    /// Checks the sizes and the limits of the router.
    ///
    /// # Errors
    /// Returns the first issue.
    pub fn check(&self) -> Result<(), MoeIssue> {
        if let Some((name, _)) = self.sizes().into_iter().find(|(_, size)| *size == 0) {
            return Err(MoeIssue::EmptySize(name));
        }
        if self.op != MoeOp::RouterTopK {
            return Ok(());
        }
        if self.top_k > 16 {
            return Err(MoeIssue::TopK(self.top_k));
        }
        let limited = matches!(
            self.router_mode,
            MoeRouterMode::SigmoidBias | MoeRouterMode::GroupTopk
        );
        if limited && self.num_experts > 512 {
            return Err(MoeIssue::Experts(self.num_experts));
        }
        Ok(())
    }
}
