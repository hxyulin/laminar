//! High-level typed SSA dataflow `graph` AST and module representation for Laminar `.lam` files.
//!
//! Unifies Laminar's low-level `kernel` definitions and high-level [`crate::graph::ModelGraph`]
//! dataflow pipelines inside a single `.lam` source file.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::dsl::{ArgRole, KernelProgram, QuantEncoding};

use super::types::{DimExpr, DimParam, TensorType};

/// A top-level reusable backend prelude block in a `.lam` file:
///
/// ```text
/// prelude cuda my_helpers {
///     r#"
///     namespace my_helpers { ... }
///     "#;
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreludeDef {
    /// Target backend family (`"cuda"`, `"metal"`, `"vulkan"`, `"cpu"`).
    pub backend: String,
    /// Unique prelude identifier referenced by `uses <name>;` inside custom kernels.
    pub name: String,
    /// Raw prelude source code emitted once per translation unit.
    pub code: String,
}

/// A parsed `.lam` module containing zero or more `prelude`, `kernel`, and `graph` definitions.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LamModule {
    /// Named backend prelude blocks in source order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub preludes: Vec<PreludeDef>,
    /// Kernel definitions in source order.
    pub kernels: Vec<KernelProgram>,
    /// High-level typed SSA dataflow graphs in source order.
    pub graphs: Vec<GraphDef>,
}

/// Top-level typed SSA dataflow `graph` definition in `.lam`.
///
/// ```text
/// #[doc("Qwen 4 MoE decode block")]
/// graph qwen4_moe_decode<B: dim = 1, H: dim = 2048, I: dim = 512, E: dim = 256, K: dim = 8>(
///     x: Tensor<[B, H], bf16>,
///     norm_w: weight Tensor<[H], bf16>,
///     ...
/// ) -> Tensor<[B, H], bf16> {
///     let h: Tensor<[B, H], bf16> = rms_norm(x, norm_w, eps = 1e-6, one_plus_weight = true);
///     ...
///     return out;
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphDef {
    /// Graph identifier.
    pub name: String,
    /// Optional `#[doc("...")]` documentation comment.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub doc: String,
    /// Symbolic dimension parameters `<B: dim = 1, H: dim = 2048, ...>`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dim_params: Vec<DimParam>,
    /// Typed graph inputs (activations, weights, states, or metadata).
    pub inputs: Vec<GraphParam>,
    /// Typed output signature (1 or more return tensors).
    pub outputs: Vec<TensorType>,
    /// Topologically ordered SSA `let` statements.
    pub stmts: Vec<GraphStmt>,
    /// Names of SSA values returned by `return ...;`.
    pub return_values: Vec<String>,
}

impl GraphDef {
    /// Collects default concrete values for all symbolic dimension parameters.
    #[must_use]
    pub fn default_dim_env(&self) -> BTreeMap<String, u64> {
        let mut env = BTreeMap::new();
        for dp in &self.dim_params {
            if let Some(v) = dp.default {
                env.insert(dp.name.clone(), v);
            }
        }
        env
    }
}

/// A typed input parameter to a `.lam` `graph`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphParam {
    /// Parameter name.
    pub name: String,
    /// Semantic buffer role (`ActivationIn`, `ReadOnlyWeight`, `State`, `Metadata`).
    pub role: ArgRole,
    /// Shaped tensor type (`Tensor<[B, H], bf16>`).
    pub ty: TensorType,
}

/// An SSA statement inside a `graph` body:
/// `let h: Tensor<[B, H], bf16> = rms_norm(x, norm_w, eps = 1e-6);`
/// or tuple binding:
/// `let (topk_ids, topk_w) = moe_route(h, router_w, top_k = K);`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphStmt {
    /// One or more bound SSA output variable names with optional explicit type annotations.
    pub bindings: Vec<(String, Option<TensorType>)>,
    /// Operator or kernel call name (`rms_norm`, `linear`, `moe_route`, or a custom `kernel`).
    pub op: String,
    /// Positional tensor variable references passed into the call.
    pub args: Vec<String>,
    /// Named attribute arguments (e.g. `eps = 1e-6`, `top_k = K`, `one_plus_weight = true`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attrs: BTreeMap<String, GraphAttrValue>,
}

/// Typed attribute literal passed to a `graph` operator invocation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum GraphAttrValue {
    /// Boolean attribute (`one_plus_weight = true`).
    Bool(bool),
    /// Symbolic or constant dimension expression (`top_k = K`, `group_size = 16`).
    Dim(DimExpr),
    /// Floating-point attribute (`eps = 1e-6`, `rope_theta = 1000000.0`).
    Float(f64),
    /// Quantization / dtype attribute (`dtype = fp8_e4m3`).
    Encoding(QuantEncoding),
    /// String attribute (`weight_key = "layers.0.norm"`).
    Str(String),
}
