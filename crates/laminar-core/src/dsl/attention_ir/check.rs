//! Checks the cache encoding and head sizes of an attention descriptor.

use std::{error::Error, fmt};

use super::{AttentionOp, AttentionSpec};
use crate::dsl::spec::QuantEncoding;

/// The reason an attention descriptor is invalid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AttentionIssue {
    /// The cache cannot use this encoding.
    CacheEncoding(QuantEncoding),
    /// The head is empty.
    EmptyHead,
    /// The encoding needs a head size that is a positive multiple of 16.
    HeadSize(usize, QuantEncoding),
    /// There are no query heads or no cache heads.
    Heads {
        /// The number of query heads.
        queries: usize,
        /// The number of key and value heads.
        caches: usize,
    },
    /// The cache heads do not divide the query heads.
    HeadRatio {
        /// The number of query heads.
        queries: usize,
        /// The number of key and value heads.
        caches: usize,
    },
    /// The cache has no splits.
    Splits(usize),
    /// `gqa_attn` does not support an NVFP4 cache.
    UnsplitCache,
}

impl fmt::Display for AttentionIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("attention_desc ")?;
        match self {
            Self::CacheEncoding(encoding) => write!(
                f,
                "`kv_enc` ({encoding}) must be one of bf16, f16, fp8_e4m3, int8, nvfp4, int4_g32"
            ),
            Self::EmptyHead => f.write_str("`head_dim` (0) must be positive"),
            Self::HeadSize(size, encoding) => write!(
                f,
                "`head_dim` ({size}) must be a positive multiple of 16 for {encoding} KV cache"
            ),
            Self::Heads { queries, caches } => write!(
                f,
                "`num_q_heads` ({queries}) and `num_kv_heads` ({caches}) must be positive"
            ),
            Self::HeadRatio { queries, caches } => write!(
                f,
                "`num_q_heads` ({queries}) must be divisible by `num_kv_heads` ({caches})"
            ),
            Self::Splits(splits) => write!(f, "`num_splits` ({splits}) must be >= 1"),
            Self::UnsplitCache => f.write_str(
                "`gqa_attn` with `kv_enc = nvfp4` should use `gqa_splitk` + `splitk_reduce`",
            ),
        }
    }
}

impl Error for AttentionIssue {}

fn ensure(valid: bool, issue: impl FnOnce() -> AttentionIssue) -> Result<(), AttentionIssue> {
    if valid { Ok(()) } else { Err(issue()) }
}

impl AttentionSpec {
    /// Checks the cache encoding, the head sizes and the splits.
    ///
    /// # Errors
    /// Returns the first issue.
    pub fn check(&self) -> Result<(), AttentionIssue> {
        use QuantEncoding as Q;
        let blocks = matches!(self.kv_enc, Q::Nvfp4 | Q::Int4G32);
        ensure(
            blocks || matches!(self.kv_enc, Q::Bf16 | Q::F16 | Q::Fp8E4m3 | Q::Int8),
            || AttentionIssue::CacheEncoding(self.kv_enc),
        )?;
        if blocks && self.op != AttentionOp::SplitkReduce {
            ensure(
                self.head_dim > 0 && self.head_dim.is_multiple_of(16),
                || AttentionIssue::HeadSize(self.head_dim, self.kv_enc),
            )?;
        }
        ensure(self.head_dim > 0, || AttentionIssue::EmptyHead)?;
        let (queries, caches) = (self.num_q_heads, self.num_kv_heads);
        ensure(queries > 0 && caches > 0, || AttentionIssue::Heads {
            queries,
            caches,
        })?;
        ensure(queries.is_multiple_of(caches), || {
            AttentionIssue::HeadRatio { queries, caches }
        })?;
        ensure(self.num_splits > 0, || {
            AttentionIssue::Splits(self.num_splits)
        })?;
        ensure(
            self.op != AttentionOp::GqaAttn || self.kv_enc != Q::Nvfp4,
            || AttentionIssue::UnsplitCache,
        )
    }
}
