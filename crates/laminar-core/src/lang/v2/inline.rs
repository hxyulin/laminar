//! Hygienic token-level alpha-renaming, `Codec` ABI & method expansion, and higher-order
//! `fn(...) -> ...` signature validation for `.lam` v2.

use std::collections::{BTreeMap, BTreeSet};

use crate::dsl::{
    ArgRole,
    block_ir::{BlockStmt, LaneStmt},
};

use super::{
    ExpansionRegistry, FnDef, FnKind, FnTypeSig,
    eval_comptime::{eval_codec_assoc, eval_comptime_fn_call},
};
use crate::lang::{
    ParseError, Span,
    generics::{
        ComptimeValue,
        assemble::{CodecPath, CodecPathForm},
    },
    lexer::{Token, TokenKind},
    parser::{InlineRenamer, InlineSource},
};

/// Maximum nested inline expansion depth to prevent cyclic recursion in device `fn` / `uniform fn`.
pub(crate) const MAX_INLINE_DEPTH: usize = 16;

/// Recorded companion buffer expansion for a kernel parameter `weight w: W`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CodecParamBinding {
    /// Concrete codec name (`"Int4G128Codec"`, `"Fp8B128Codec"`, `"Bf16Codec"`).
    pub(crate) codec_name: String,
    /// Synthesized companion parameter names in declaration order (e.g. `["w_scales"]`).
    pub(crate) companion_names: Vec<String>,
}

/// Outcome of matching a function argument against its required signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignatureDecision {
    /// Accept the function argument.
    Match,
    /// A uniform helper cannot fill a non-uniform parameter.
    Uniform,
    /// The number of parameters differs.
    Arity,
    /// Zero-based index of the first mismatched parameter.
    Parameter(usize),
    /// The return type differs.
    Return,
    /// No user definition or compatible builtin exists.
    Unknown,
}

/// Resolve a signature mismatch. The optional user definition takes precedence over builtins.
pub type SignatureChecker<'a> =
    dyn Fn(&str, &FnTypeSig, Option<&FnDef>) -> Result<SignatureDecision, ParseError> + 'a;

/// Validates that candidate function name `fn_name` satisfies the higher-order signature `sig`.
pub(crate) fn validate_fn_arg_matches_sig(
    fn_name: &str,
    sig: &FnTypeSig,
    registry: &ExpansionRegistry<'_>,
    span: Span,
) -> Result<(), ParseError> {
    use SignatureDecision as D;
    let def = registry.items.lookup_fn(fn_name);
    let decision = match registry.signature_checker {
        Some(check) => check(fn_name, sig, def)?,
        None => check_signature(fn_name, sig, def),
    };
    let invalid = || ParseError::new(span, "invalid higher-order signature decision");
    let message = match (decision, def) {
        (D::Match, _) => return Ok(()),
        (D::Uniform, Some(_)) => {
            format!("cannot pass `uniform fn {fn_name}` to non-uniform function parameter `{sig}`")
        }
        (D::Arity, Some(def)) => format!(
            "function `{fn_name}` takes {} parameter(s), but `{sig}` requires {}",
            def.params.len(),
            sig.params.len()
        ),
        (D::Parameter(idx), Some(def)) => {
            let actual = def
                .params
                .get(idx)
                .ok_or_else(invalid)?
                .ty
                .canonical_label();
            let expected = sig.params.get(idx).ok_or_else(invalid)?;
            format!(
                "function `{fn_name}` parameter #{idx} has type `{actual}`, expected `{expected}` for `{sig}`"
            )
        }
        (D::Return, Some(def)) => format!(
            "function `{fn_name}` returns `{}`, expected `{}` for `{sig}`",
            def.ret_type.as_deref().unwrap_or("()"),
            sig.ret.as_deref().unwrap_or("()")
        ),
        (D::Unknown, None) => format!(
            "unknown function `{fn_name}` for higher-order parameter `{sig}` (declare `fn {fn_name}(...)` or pass a matching built-in)"
        ),
        _ => return Err(invalid()),
    };
    Err(ParseError::new(span, message))
}

fn check_signature(fn_name: &str, sig: &FnTypeSig, def: Option<&FnDef>) -> SignatureDecision {
    use SignatureDecision as D;
    if let Some(def) = def {
        if def.kind == FnKind::Uniform && !sig.is_uniform {
            return D::Uniform;
        }
        if def.params.len() != sig.params.len() {
            return D::Arity;
        }
        for (idx, (p, expected)) in def.params.iter().zip(&sig.params).enumerate() {
            if p.ty.canonical_label() != *expected {
                return D::Parameter(idx);
            }
        }
        if def.ret_type != sig.ret {
            return D::Return;
        }
        return D::Match;
    }

    // Built-in pure scalar math functions match `fn(f32, ...) -> f32`.
    let builtin_arity = match fn_name {
        "silu" | "sigmoid" | "gelu" | "relu" | "relu2" | "erf" | "sign" | "exp" | "fast_exp2"
        | "log" | "sqrt" | "rsqrt" | "abs" | "tanh" | "floor" | "ceil" | "round_even" | "sin"
        | "cos" => Some(1usize),
        "min" | "max" | "pow" => Some(2usize),
        "clamp" | "fma" => Some(3usize),
        _ => None,
    };
    if let Some(arity) = builtin_arity
        && sig.params.len() == arity
        && sig.params.iter().all(|p| p == "f32")
        && sig.ret.as_deref() == Some("f32")
    {
        D::Match
    } else {
        D::Unknown
    }
}

fn role_keyword(role: ArgRole) -> &'static str {
    match role {
        ArgRole::ReadOnlyWeight => "weight",
        ArgRole::ActivationIn => "act",
        ArgRole::Output => "out",
        ArgRole::Scratch => "scratch",
        ArgRole::State => "state",
        ArgRole::Metadata => "meta",
    }
}

/// Expand the codec parameters of a kernel, given the tokens between its parentheses.
///
/// `weight w: W` becomes `weight w: <storage>` when `W` resolves to a codec. One
/// `<role> w_<name>: <encoding>` follows for each companion, in declaration order.
/// Returns the companions of each codec parameter.
pub(crate) fn expand_codec_param_list_tokens(
    tokens: &[Token],
    env: &BTreeMap<String, ComptimeValue>,
    registry: &ExpansionRegistry<'_>,
    out: &mut Vec<Token>,
) -> Result<BTreeMap<String, CodecParamBinding>, ParseError> {
    let mut bindings = BTreeMap::new();
    for (index, param) in registry.codec_params(tokens, env)?.into_iter().enumerate() {
        let entry = &tokens[param.tokens.clone()];
        if index > 0 {
            out.push(Token {
                kind: TokenKind::Comma,
                span: entry[0].span,
            });
        }
        let Some((colon, codec)) = param.codec else {
            out.extend_from_slice(entry);
            continue;
        };
        let codec = registry.items.codec_at(codec);
        let span = tokens[colon + 1].span;
        let TokenKind::Ident(name) = &tokens[colon - 1].kind else {
            unreachable!("a codec parameter has a name");
        };
        out.extend_from_slice(&tokens[param.tokens.start..=colon]);
        out.push(Token {
            kind: TokenKind::Ident(codec.storage.clone()),
            span,
        });
        // The shape after the codec name still applies: `W[N, K]`.
        out.extend_from_slice(&tokens[colon + 2..param.tokens.end]);

        let mut companion_names = Vec::with_capacity(codec.companions.len());
        for companion in &codec.companions {
            let full_name = format!("{name}_{}", companion.name);
            let kinds = [
                TokenKind::Comma,
                TokenKind::Ident(role_keyword(companion.role).to_owned()),
                TokenKind::Ident(full_name.clone()),
                TokenKind::Colon,
                TokenKind::Ident(companion.encoding.clone()),
            ];
            out.extend(kinds.map(|kind| Token { kind, span }));
            companion_names.push(full_name);
        }
        bindings.insert(
            name.clone(),
            CodecParamBinding {
                codec_name: codec.name.clone(),
                companion_names,
            },
        );
    }
    Ok(bindings)
}

/// Expand one resolved codec path and return the position after it.
///
/// A method call names the concrete codec and passes the companions of a codec
/// parameter after it. An associated constant becomes its value.
pub(crate) fn expand_codec_path<F>(
    tokens: &[Token],
    path: &CodecPath,
    registry: &ExpansionRegistry<'_>,
    codec_bindings: &BTreeMap<String, CodecParamBinding>,
    out: &mut Vec<Token>,
    mut expand_arg_slice: F,
) -> Result<usize, ParseError>
where
    F: FnMut(&[Token], &mut Vec<Token>) -> Result<(), ParseError>,
{
    let codec = registry.items.codec_at(path.codec);
    let span = tokens[path.at].span;
    let member = &tokens[path.at + 3];
    let TokenKind::Ident(name) = &member.kind else {
        unreachable!("a codec path has a member name");
    };
    let (close, args, companions) = match &path.form {
        CodecPathForm::Constant => {
            let value = eval_codec_assoc(&codec.name, name, registry, member.span)?;
            push_comptime_value_tokens(&value, span, out);
            return Ok(path.at + 4);
        }
        CodecPathForm::MissingMethod => {
            return Err(ParseError::new(
                member.span,
                format!("codec `{}` has no method `{name}`", codec.name),
            ));
        }
        CodecPathForm::Unterminated => {
            return Err(ParseError::new(
                tokens[path.at + 4].span,
                "unterminated `(` in codec method call",
            ));
        }
        CodecPathForm::Call {
            close,
            args,
            companions,
        } => (*close, args, *companions),
    };
    let comma = Token {
        kind: TokenKind::Comma,
        span,
    };
    out.push(Token {
        kind: TokenKind::Ident(codec.name.clone()),
        span,
    });
    out.extend([TokenKind::Colon, TokenKind::Colon].map(|kind| Token { kind, span }));
    out.extend_from_slice(&tokens[path.at + 3..path.at + 5]);
    for (index, arg) in args.iter().enumerate() {
        if index > 0 {
            out.push(comma.clone());
        }
        expand_arg_slice(&tokens[arg.clone()], out)?;
        if index == 0
            && companions
            && let TokenKind::Ident(buffer) = &tokens[arg.start].kind
            && let Some(binding) = codec_bindings.get(buffer)
        {
            for companion in &binding.companion_names {
                out.push(comma.clone());
                out.push(Token {
                    kind: TokenKind::Ident(companion.clone()),
                    span,
                });
            }
        }
    }
    out.push(tokens[close].clone());
    Ok(close + 1)
}

fn push_comptime_value_tokens(val: &ComptimeValue, span: Span, out: &mut Vec<Token>) {
    match val {
        ComptimeValue::Dtype(s)
        | ComptimeValue::Ident(s)
        | ComptimeValue::Codec(s)
        | ComptimeValue::FnRef(s) => out.push(Token {
            kind: TokenKind::Ident(s.clone()),
            span,
        }),
        ComptimeValue::Bool(b) => out.push(Token {
            kind: TokenKind::Ident(if *b { "true" } else { "false" }.to_owned()),
            span,
        }),
        ComptimeValue::Str(s) => out.push(Token {
            kind: TokenKind::String(s.clone()),
            span,
        }),
        ComptimeValue::Int(n) => {
            if *n < 0 {
                out.push(Token {
                    kind: TokenKind::Minus,
                    span,
                });
            }
            out.push(Token {
                kind: TokenKind::Int(n.unsigned_abs()),
                span,
            });
        }
    }
}

// Check the whole reply against the original spellings. A local declaration
// can itself be a rename target before its uses appear in the reply.
fn apply_inline_renames(
    tokens: &mut [Token],
    inline_id: usize,
    param_renames: &BTreeMap<String, String>,
    rename: &InlineRenamer<'_>,
) -> Result<(), ParseError> {
    let params: Vec<_> = param_renames.keys().map(String::as_str).collect();
    let edits = rename(tokens, &params)?;
    let mut replacements = Vec::with_capacity(edits.len());
    let mut next = 0;
    for edit in edits {
        let Some(token) = tokens.get(edit.at) else {
            return Err(ParseError::new(
                tokens[0].span,
                "inline rename outside helper body",
            ));
        };
        let TokenKind::Ident(name) = &token.kind else {
            return Err(ParseError::new(
                token.span,
                "inline rename requires an identifier",
            ));
        };
        if edit.at < next {
            return Err(ParseError::new(
                token.span,
                "duplicate or out-of-order inline rename",
            ));
        }
        next = edit.at + 1;
        let replacement = match edit.source {
            InlineSource::Parameter(i) if params.get(i).copied() == Some(name.as_str()) => {
                param_renames[name].clone()
            }
            InlineSource::Local(i)
                if !param_renames.contains_key(name)
                    && tokens
                        .get(i)
                        .is_some_and(|source| source.kind == token.kind) =>
            {
                format!("__inl{inline_id}_{name}")
            }
            _ => return Err(ParseError::new(token.span, "invalid inline rename source")),
        };
        replacements.push((edit.at, replacement));
    }
    for (at, replacement) in replacements {
        tokens[at].kind = TokenKind::Ident(replacement);
    }
    Ok(())
}

/// Tokenizes `def.body_source` and applies hygienic alpha-renaming to all parameters and local
/// variable declarations so the inlined body can be parsed directly without colliding with any
/// caller variable names.
///
/// `param_renames` maps each formal parameter name to its bound target identifier (either the
/// caller's buffer/variable name for by-ref params or `__inl{id}_{param}` for value params).
pub(crate) fn alpha_rename_fn_body_tokens(
    registry: &ExpansionRegistry<'_>,
    def: &FnDef,
    inline_id: usize,
    param_renames: &BTreeMap<String, String>,
) -> Result<Vec<Token>, ParseError> {
    let mut tokens = registry.tokenize(&def.body_source)?;
    let line_offset = def.body_start_line.saturating_sub(1);
    for t in &mut tokens {
        t.span.line += line_offset;
    }
    if let Some(rename) = registry.inline_renamer {
        apply_inline_renames(&mut tokens, inline_id, param_renames, rename)?;
        return Ok(tokens);
    }

    // Collect every locally declared identifier inside the body so nested calls never shadow/collide.
    let mut renames = param_renames.clone();
    let mut local_decls = BTreeSet::new();
    for i in 0..tokens.len() {
        let TokenKind::Ident(ref kw) = tokens[i].kind else {
            continue;
        };
        let decl_idx = match kw.as_str() {
            "let" => {
                if i + 1 < tokens.len()
                    && matches!(&tokens[i + 1].kind, TokenKind::Ident(m) if m == "mut")
                {
                    Some(i + 2)
                } else {
                    Some(i + 1)
                }
            }
            "local" | "for" | "lane_for" | "for_uniform" | "comptime_for" | "frag_zero" => {
                Some(i + 1)
            }
            "comptime"
                if i + 1 < tokens.len()
                    && matches!(&tokens[i + 1].kind, TokenKind::Ident(f) if f == "for") =>
            {
                Some(i + 2)
            }
            _ => None,
        };
        if let Some(di) = decl_idx
            && di < tokens.len()
            && let TokenKind::Ident(ref vname) = tokens[di].kind
        {
            local_decls.insert(vname.clone());
        }
    }
    for v in local_decls {
        renames
            .entry(v.clone())
            .or_insert_with(|| format!("__inl{inline_id}_{v}"));
    }

    // Rewrite identifier occurrences, skipping field names after `.` or `::` and named option keys
    // (`key = val`) inside parenthesized call arguments.
    let mut paren_depth = 0usize;
    for i in 0..tokens.len() {
        match tokens[i].kind {
            TokenKind::LParen => {
                paren_depth += 1;
                continue;
            }
            TokenKind::RParen => {
                paren_depth = paren_depth.saturating_sub(1);
                continue;
            }
            _ => {}
        }
        // A range bound in `start..end` still names a variable.
        let after_member_dot = i > 0
            && tokens[i - 1].kind == TokenKind::Dot
            && (i < 2 || tokens[i - 2].kind != TokenKind::Dot);
        let after_path = i >= 2
            && tokens[i - 1].kind == TokenKind::Colon
            && tokens[i - 2].kind == TokenKind::Colon;
        let is_named_call_arg_key =
            paren_depth > 0 && i + 1 < tokens.len() && tokens[i + 1].kind == TokenKind::Eq;
        if after_member_dot || after_path || is_named_call_arg_key {
            continue;
        }
        if let TokenKind::Ident(ref mut name) = tokens[i].kind
            && let Some(mapped) = renames.get(name.as_str())
        {
            *name = mapped.clone();
        }
    }

    Ok(tokens)
}

/// Losslessly lifts a [`LaneStmt`] produced by inlining a pure `fn` into a [`BlockStmt`] when
/// called at CTA-uniform level inside `block { ... }`.
#[must_use]
pub(crate) fn lane_stmt_to_block_stmt(stmt: LaneStmt) -> BlockStmt {
    match stmt {
        LaneStmt::Let { name, ty, expr } => BlockStmt::Let { name, ty, expr },
        LaneStmt::LocalArray { name, elem_ty, len } => BlockStmt::LocalArray { name, elem_ty, len },
        LaneStmt::Assign { name, expr } => BlockStmt::Assign { name, expr },
        LaneStmt::Store {
            space,
            buf,
            elem_ty,
            index,
            value,
            scope,
            align,
        } => BlockStmt::Store {
            space,
            buf,
            elem_ty,
            index,
            value,
            scope,
            align,
        },
        LaneStmt::VecStore(vs) => BlockStmt::VecStore(vs),
        LaneStmt::AtomicRmw {
            dst,
            space,
            buf,
            elem_ty,
            index,
            value,
            op,
        } => BlockStmt::AtomicRmw {
            dst,
            space,
            buf,
            elem_ty,
            index,
            value,
            op,
        },
        LaneStmt::If {
            cond,
            then_body,
            else_body,
        } => BlockStmt::LaneIf {
            cond,
            then_body,
            else_body,
        },
        LaneStmt::For {
            var,
            ty,
            start,
            end,
            step,
            unroll,
            body,
        } => BlockStmt::LaneFor {
            var,
            ty,
            start,
            end,
            step,
            unroll,
            body,
        },
        LaneStmt::ComptimeIf {
            cond,
            then_body,
            else_body,
        } => BlockStmt::ComptimeIf {
            cond,
            then_body: then_body.into_iter().map(lane_stmt_to_block_stmt).collect(),
            else_body: else_body.into_iter().map(lane_stmt_to_block_stmt).collect(),
        },
        LaneStmt::ComptimeFor {
            var,
            start,
            end,
            body,
        } => BlockStmt::ComptimeFor {
            var,
            start,
            end,
            body: body.into_iter().map(lane_stmt_to_block_stmt).collect(),
        },
        LaneStmt::Comment(c) => BlockStmt::Comment(c),
    }
}

/// Evaluates a `comptime fn` call if all arguments are compile-time constants; returns `Ok(None)`
/// if any argument is runtime-dependent (caller should fall back to inlining as a device expr).
pub(crate) fn try_eval_comptime_fn_call(
    fn_name: &str,
    const_args: Option<Vec<ComptimeValue>>,
    registry: &ExpansionRegistry<'_>,
    span: Span,
) -> Result<Option<ComptimeValue>, ParseError> {
    let Some(args) = const_args else {
        return Ok(None);
    };
    Ok(Some(eval_comptime_fn_call(fn_name, &args, registry, span)?))
}
