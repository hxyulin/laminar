//! High-level typed SSA dataflow `graph` AST and module representation for Laminar `.lam` files.
//!
//! Unifies Laminar's low-level `kernel` definitions and high-level [`crate::graph::ModelGraph`]
//! dataflow pipelines inside a single `.lam` source file.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use serde::{Deserialize, Serialize};

use crate::dsl::{ArgRole, KernelProgram, QuantEncoding};

use super::{
    generics::{ExportItem, KernelTemplateDef, SymbolProvenance},
    types::{DimExpr, DimParam, TensorType},
    v2::{CodecDef, FnDef},
};

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if predicate requires &bool signature."
)]
const fn is_false(b: &bool) -> bool {
    !*b
}

/// Type reference in a `.lam` `graph` signature, `let` annotation, or `type` alias RHS.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum GraphTypeRef {
    /// Concrete shaped tensor type (`Tensor<[B, H], bf16>`).
    Tensor(TensorType),
    /// Named `type` alias instantiation (`Act` or `W<M, K>`).
    Alias {
        /// Declared alias name.
        name: String,
        /// Symbolic dimension arguments (`<M, K>`), empty for non-generic aliases.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        args: Vec<DimExpr>,
    },
}

impl fmt::Display for GraphTypeRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tensor(tt) => write!(f, "{tt}"),
            Self::Alias { name, args } => {
                f.write_str(name)?;
                if !args.is_empty() {
                    f.write_str("<")?;
                    for (i, a) in args.iter().enumerate() {
                        if i > 0 {
                            f.write_str(", ")?;
                        }
                        write!(f, "{a}")?;
                    }
                    f.write_str(">")?;
                }
                Ok(())
            }
        }
    }
}

/// Explicit module-level or graph-local `type` alias declaration:
/// - `type Act = Tensor<[B, H], bf16>;`
/// - `type Act<B, D> = Tensor<[B, D], bf16>;`
/// - `type W<M, K> = weight Tensor<[M, K], nvfp4>;`
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypeAliasDef {
    /// Alias identifier.
    pub name: String,
    /// Optional generic dimension parameter names (`<M, K>`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub params: Vec<String>,
    /// Optional buffer parameter role (`weight`, `state`, `meta`, `scratch`, `out`, `act`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<ArgRole>,
    /// Target tensor type or chained alias reference.
    pub target: GraphTypeRef,
}

/// Surface binary operator sugar in a `.lam` `graph` statement (`a + b` / `a * b`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphBinSugar {
    /// `lhs + rhs` (desugars to `add(lhs, rhs)`).
    Add,
    /// `lhs * rhs` (desugars to `mul(lhs, rhs)`).
    Mul,
}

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

/// A parsed `.lam` module containing zero or more `mod`, `import`, `prelude`, `type`, `kernel`, `graph`, and `rewrite` definitions.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LamModule {
    /// Top-level `import "<rel_path>";` directives in source order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub imports: Vec<String>,
    /// Top-level `mod <name>;` submodule declarations in source order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mods: Vec<String>,
    /// Named backend prelude blocks in source order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub preludes: Vec<PreludeDef>,
    /// Module-level `type` alias declarations in source order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub type_aliases: Vec<TypeAliasDef>,
    /// Top-level `.lam` v2 inline functions (`comptime fn`, `fn`, `uniform fn`) in source order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub functions: Vec<FnDef>,
    /// Top-level `.lam` v2 `codec` definitions in source order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub codecs: Vec<CodecDef>,
    /// Concrete kernel definitions in source order (includes monomorphized `export` instances).
    pub kernels: Vec<KernelProgram>,
    /// Generic kernel templates (`kernel foo<T: dtype, comptime K: u32>`) in source order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kernel_templates: Vec<KernelTemplateDef>,
    /// Top-level monomorphization directives (`export`, `for comptime`, `comptime if`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exports: Vec<ExportItem>,
    /// Names of kernels in `kernels` that were produced by expanding `exports` (skipped when
    /// formatting so `laminar fmt` round-trips generic templates + exports losslessly).
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub expanded_kernel_names: BTreeSet<String>,
    /// Source provenance for every concrete and monomorphized kernel in `kernels`, keyed by
    /// kernel name (powers `laminar symbols`, `laminar expand`, and `laminar lsp`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub symbol_provenance: BTreeMap<String, SymbolProvenance>,
    /// High-level typed SSA dataflow graphs in source order.
    pub graphs: Vec<GraphDef>,
    /// Declarative algebraic/fusion `rewrite` rules in source order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rewrites: Vec<RewriteDef>,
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
    /// Typed output signature (1 or more resolved return tensors).
    pub outputs: Vec<TensorType>,
    /// Optional surface `type` alias references for each output (for lossless formatting).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub output_type_refs: Vec<Option<GraphTypeRef>>,
    /// Graph-local `type` alias declarations in source order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub type_aliases: Vec<TypeAliasDef>,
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
    /// Resolved semantic buffer role (`ActivationIn`, `ReadOnlyWeight`, `State`, `Metadata`).
    pub role: ArgRole,
    /// Resolved shaped tensor type (`Tensor<[B, H], bf16>`).
    pub ty: TensorType,
    /// Original `type` alias reference when declared via an alias (for lossless formatting).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub type_alias: Option<GraphTypeRef>,
    /// `true` when `role` was supplied by `type_alias` rather than written explicitly on the parameter.
    #[serde(default, skip_serializing_if = "is_false")]
    pub role_from_alias: bool,
}

/// An SSA statement inside a `graph` body:
/// `let h: Tensor<[B, H], bf16> = rms_norm(x, norm_w, eps = 1e-6);`
/// `let h = rms_norm(x, norm_w, eps = 1e-6);`
/// `let out = x + residual;`
/// or tuple binding:
/// `let (topk_ids, topk_w) = moe_route(h, router_w, top_k = K);`
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphStmt {
    /// One or more bound SSA output variable names with optional explicit resolved type annotations.
    pub bindings: Vec<(String, Option<TensorType>)>,
    /// Optional surface `type` alias references parallel to `bindings` (for lossless formatting).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub binding_type_refs: Vec<Option<GraphTypeRef>>,
    /// Operator or kernel call name (`rms_norm`, `linear`, `moe_route`, or a custom `kernel`).
    pub op: String,
    /// Positional tensor variable references passed into the call.
    pub args: Vec<String>,
    /// Named attribute arguments (e.g. `eps = 1e-6`, `top_k = K`, `one_plus_weight = true`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attrs: BTreeMap<String, GraphAttrValue>,
    /// Optional binary operator surface syntax (`+` / `*`) preserved for canonical formatting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bin_sugar: Option<GraphBinSugar>,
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

/// Parameter type in a declarative `.lam` `rewrite` rule.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RewriteParamType {
    /// Shaped tensor parameter (`x: Tensor<[B, H], bf16>`, `w: weight Tensor<[H], bf16>`).
    Tensor {
        /// Semantic buffer role (`ActivationIn`, `ReadOnlyWeight`, ...).
        role: ArgRole,
        /// Shaped tensor type.
        ty: TensorType,
    },
    /// Scalar numeric parameter (`eps: f32`, `alpha: f64`, `k: u32`).
    Scalar(QuantEncoding),
    /// Boolean attribute parameter (`flag: bool`).
    Bool,
}

/// A typed parameter bound by a top-level `rewrite` rule.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewriteParam {
    /// Parameter name.
    pub name: String,
    /// Parameter type (tensor, scalar numeric, or bool).
    pub ty: RewriteParamType,
}

/// Recursive operator pattern expression on the LHS or RHS of a `rewrite` rule.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum PatternExpr {
    /// Reference to a bound parameter variable (`x`, `res`, `w`).
    Var(String),
    /// Operator invocation (`rms_norm(x, w, eps = eps, one_plus_weight = true)`).
    Call {
        /// Operator name.
        op: String,
        /// Positional sub-pattern arguments.
        args: Vec<PatternExpr>,
        /// Named attribute arguments.
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        attrs: BTreeMap<String, GraphAttrValue>,
    },
}

/// Comparison operator supported in [`RewriteGuard`] predicates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RewriteCmpOp {
    /// `==`
    Eq,
    /// `!=`
    Ne,
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
}

impl RewriteCmpOp {
    /// Canonical `.lam` operator token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }
}

/// Boolean applicability & numerical-soundness guard attached via `where <guard>;`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum RewriteGuard {
    /// Numerical tolerance bound (`max_abs_err <= 1e-2`).
    MaxAbsErrLe(f64),
    /// Tensor dtype check (`dtype(x) == bf16` or `dtype(x) != f32`).
    DtypeCmp {
        /// Tensor parameter name.
        var: String,
        /// `true` for `==`, `false` for `!=`.
        eq: bool,
        /// Expected/excluded encoding.
        dtype: QuantEncoding,
    },
    /// Tensor rank check (`rank(x) == 2`).
    RankCmp {
        /// Tensor parameter name.
        var: String,
        /// Comparison operator.
        op: RewriteCmpOp,
        /// Expected rank.
        rank: usize,
    },
    /// Logical conjunction (`lhs && rhs`).
    And(Box<RewriteGuard>, Box<RewriteGuard>),
    /// Logical disjunction (`lhs || rhs`).
    Or(Box<RewriteGuard>, Box<RewriteGuard>),
}

impl RewriteGuard {
    /// Extracts the tightest `max_abs_err <= <tol>` bound present in this guard, if any.
    #[must_use]
    pub fn min_max_abs_err(&self) -> Option<f64> {
        match self {
            Self::MaxAbsErrLe(tol) => Some(*tol),
            Self::DtypeCmp { .. } | Self::RankCmp { .. } => None,
            Self::And(a, b) | Self::Or(a, b) => match (a.min_max_abs_err(), b.min_max_abs_err()) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            },
        }
    }
}

/// Top-level declarative algebraic/fusion `rewrite` rule in `.lam`:
///
/// ```text
/// rewrite fuse_post_norm_add(
///     x: Tensor<[B, H], bf16>,
///     res: Tensor<[B, H], bf16>,
///     w: weight Tensor<[H], bf16>,
///     eps: f32,
/// ) {
///     add(res, rms_norm(x, w, eps = eps, one_plus_weight = true))
///         => post_norm_add_rmsnorm(res, x, w, eps = eps)
///         where max_abs_err <= 1e-2 && dtype(x) == bf16;
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RewriteDef {
    /// Rule identifier.
    pub name: String,
    /// Optional `#[doc("...")]` documentation string.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub doc: String,
    /// Typed parameters bound across `lhs`, `rhs`, and `guard`.
    pub params: Vec<RewriteParam>,
    /// Source pattern to match.
    pub lhs: PatternExpr,
    /// Replacement pattern.
    pub rhs: PatternExpr,
    /// Optional `where ...;` guard predicate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guard: Option<RewriteGuard>,
    /// Maximum allowed absolute numerical error verified against `reference_eval`.
    pub max_abs_tol: f64,
}

/// Summary report returned by [`super::verify_rewrite_soundness`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RewriteVerifyReport {
    /// Verified rewrite rule name.
    pub name: String,
    /// Number of deterministic + edge-case test vectors evaluated.
    pub cases_tested: usize,
    /// Total output elements compared across all cases.
    pub elements_checked: usize,
    /// Maximum observed absolute difference `|lhs - rhs|` across all cases.
    pub max_abs_diff: f64,
    /// Configured tolerance threshold (`RewriteDef::max_abs_tol`).
    pub tolerance: f64,
}
