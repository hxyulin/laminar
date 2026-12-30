//! Native-width integer storage. Wire formats use little-endian bytes.
use super::{ParseError, TokenCursor, fmt};
use crate::dsl::{QuantEncoding, ScalarType};
use anyhow::ensure;

/// Integer types supported by host value maps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntType {
    /// Unsigned byte.
    U8,
    /// Unsigned word.
    U32,
    /// Signed word.
    I32,
}
impl fmt::Display for IntType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::U8 => "u8",
            Self::U32 => "u32",
            Self::I32 => "i32",
        })
    }
}

impl IntType {
    pub(super) fn named(name: &str) -> Option<Self> {
        match name {
            "u8" => Some(Self::U8),
            "i32" => Some(Self::I32),
            "u32" => Some(Self::U32),
            _ => None,
        }
    }
    pub(super) fn parse(cur: &mut TokenCursor<'_>) -> Result<Self, ParseError> {
        let (ty, span) = cur.expect_ident("integer type")?;
        Self::named(&ty).ok_or_else(|| ParseError::new(span, "expected u8, u32 or i32"))
    }
    pub(super) fn limits(self) -> (i64, i64) {
        match self {
            Self::U8 => (0, 255),
            Self::U32 => (0, i64::from(u32::MAX)),
            Self::I32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
        }
    }
    /// Whether a literal or caller argument fits this type.
    #[must_use]
    pub fn contains(self, v: i64) -> bool {
        let (lo, hi) = self.limits();
        (lo..=hi).contains(&v)
    }
    pub(super) fn encoding(self) -> QuantEncoding {
        match self {
            Self::U8 => QuantEncoding::U8,
            Self::U32 => QuantEncoding::U32,
            Self::I32 => QuantEncoding::I32,
        }
    }
    pub(super) fn scalar(self) -> ScalarType {
        match self {
            Self::U8 => ScalarType::U8,
            Self::U32 => ScalarType::U32,
            Self::I32 => ScalarType::I32,
        }
    }
    /// Storage width in bytes.
    #[must_use]
    pub fn width(self) -> usize {
        self.scalar().byte_size()
    }
}

/// A vector of exact integer values. Its variant fixes the storage ABI.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(untagged)]
pub enum IntTensor {
    /// Byte elements.
    U8(Vec<u8>),
    /// Unsigned word elements.
    U32(Vec<u32>),
    /// Signed word elements.
    I32(Vec<i32>),
}

impl IntTensor {
    /// Element type.
    #[must_use]
    pub fn ty(&self) -> IntType {
        match self {
            Self::U8(_) => IntType::U8,
            Self::U32(_) => IntType::U32,
            Self::I32(_) => IntType::I32,
        }
    }
    /// Number of elements.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I32(v) => v.len(),
        }
    }
    /// Whether this vector has zero elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Encode a staging buffer.
    #[must_use]
    pub fn bytes(&self) -> Vec<u8> {
        match self {
            Self::U8(v) => v.clone(),
            Self::U32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::I32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }

    /// Decode a checked result buffer.
    pub fn from_bytes(ty: IntType, bytes: &[u8]) -> anyhow::Result<Self> {
        let (words, tail) = bytes.as_chunks::<4>();
        ensure!(ty == IntType::U8 || tail.is_empty(), "partial integer word");
        Ok(match ty {
            IntType::U8 => Self::U8(bytes.to_vec()),
            IntType::U32 => Self::U32(words.iter().copied().map(u32::from_le_bytes).collect()),
            IntType::I32 => Self::I32(words.iter().copied().map(i32::from_le_bytes).collect()),
        })
    }
}
