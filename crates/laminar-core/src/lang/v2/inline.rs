//! Hygienic token-level alpha-renaming, `Codec` ABI & method expansion, and higher-order
//! `fn(...) -> ...` signature validation for `.lam` v2.

use std::collections::{BTreeMap, BTreeSet};

use crate::dsl::{
    ArgRole,
    block_ir::{BlockStmt, LaneStmt},
};

use super::{
    CodecDef, ExpansionRegistry, FnDef, FnKind, FnTypeSig,
    eval_comptime::{eval_codec_assoc, eval_comptime_fn_call},
};
use crate::lang::{
    ParseError, Span,
    generics::ComptimeValue,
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

/// Expands codec-typed parameters inside a kernel's `(...)` parameter list token slice
/// (excluding the outer `(` and `)`).
///
/// Any parameter `weight w: W` (where `W` resolves in `env` to `ComptimeValue::Codec(cname)` or
/// directly names a declared `codec` in `registry`) expands into:
/// - `weight w: <W::storage>`
/// - `<comp.role> w_<comp.name>: <comp.encoding>` for each companion in `W::companions`.
///
/// Returns `(expanded_tokens, codec_param_bindings)`.
pub(crate) fn expand_codec_param_list_tokens(
    param_tokens: &[Token],
    env: &BTreeMap<String, ComptimeValue>,
    registry: &ExpansionRegistry<'_>,
) -> (Vec<Token>, BTreeMap<String, CodecParamBinding>) {
    let mut out = Vec::with_capacity(param_tokens.len() + 16);
    let mut bindings = BTreeMap::new();

    // Split param_tokens at top-level commas (outside `(...)`, `[...]`, `<...>`).
    let mut start = 0usize;
    let mut i = 0usize;
    let mut pdepth = 0usize;
    let mut bdepth = 0usize;
    let mut adepth = 0usize;
    while i <= param_tokens.len() {
        let at_sep = i == param_tokens.len()
            || (pdepth == 0
                && bdepth == 0
                && adepth == 0
                && param_tokens[i].kind == TokenKind::Comma);
        if at_sep {
            let entry = &param_tokens[start..i];
            if !entry.is_empty() {
                if !out.is_empty() {
                    out.push(Token {
                        kind: TokenKind::Comma,
                        span: entry[0].span,
                    });
                }
                expand_single_param_entry(entry, env, registry, &mut out, &mut bindings);
            }
            start = i + 1;
        } else {
            match param_tokens[i].kind {
                TokenKind::LParen => pdepth += 1,
                TokenKind::RParen => pdepth = pdepth.saturating_sub(1),
                TokenKind::LBracket => bdepth += 1,
                TokenKind::RBracket => bdepth = bdepth.saturating_sub(1),
                TokenKind::Lt => adepth += 1,
                TokenKind::Gt => adepth = adepth.saturating_sub(1),
                _ => {}
            }
        }
        i += 1;
    }

    (out, bindings)
}

fn resolve_codec<'a>(
    name: &str,
    env: &BTreeMap<String, ComptimeValue>,
    registry: &'a ExpansionRegistry<'a>,
) -> Option<&'a CodecDef> {
    if let Some(ComptimeValue::Codec(cname)) = env.get(name) {
        return registry.items.lookup_codec(cname);
    }
    registry.items.lookup_codec(name)
}

fn expand_single_param_entry(
    entry: &[Token],
    env: &BTreeMap<String, ComptimeValue>,
    registry: &ExpansionRegistry<'_>,
    out: &mut Vec<Token>,
    bindings: &mut BTreeMap<String, CodecParamBinding>,
) {
    // Pattern: `<role> [(mods)] <pname> : <CodecName> [shape...]`
    let Some(colon_idx) = entry.iter().position(|t| t.kind == TokenKind::Colon) else {
        out.extend_from_slice(entry);
        return;
    };
    if colon_idx == 0 || colon_idx + 1 >= entry.len() {
        out.extend_from_slice(entry);
        return;
    }
    // Check if the first token after `:` is a codec name.
    let TokenKind::Ident(ref type_ident) = entry[colon_idx + 1].kind else {
        out.extend_from_slice(entry);
        return;
    };
    let Some(codec) = resolve_codec(type_ident, env, registry) else {
        out.extend_from_slice(entry);
        return;
    };
    let TokenKind::Ident(ref pname) = entry[colon_idx - 1].kind else {
        out.extend_from_slice(entry);
        return;
    };
    let span = entry[colon_idx + 1].span;

    // Emit primary parameter with `<codec.storage>` substituted for `<CodecName>`.
    out.extend_from_slice(&entry[..=colon_idx]);
    out.push(Token {
        kind: TokenKind::Ident(codec.storage.clone()),
        span,
    });
    // Preserve any trailing shape tokens after `<CodecName>` (e.g. `[N, K]`).
    out.extend_from_slice(&entry[colon_idx + 2..]);

    // Synthesize companion parameters in deterministic declaration order.
    let mut comp_names = Vec::with_capacity(codec.companions.len());
    for comp in &codec.companions {
        let full_name = format!("{pname}_{}", comp.name);
        out.push(Token {
            kind: TokenKind::Comma,
            span,
        });
        out.push(Token {
            kind: TokenKind::Ident(role_keyword(comp.role).to_owned()),
            span,
        });
        out.push(Token {
            kind: TokenKind::Ident(full_name.clone()),
            span,
        });
        out.push(Token {
            kind: TokenKind::Colon,
            span,
        });
        out.push(Token {
            kind: TokenKind::Ident(comp.encoding.clone()),
            span,
        });
        comp_names.push(full_name);
    }

    bindings.insert(
        pname.clone(),
        CodecParamBinding {
            codec_name: codec.name.clone(),
            companion_names: comp_names,
        },
    );
}

/// Checks whether `tokens[i..]` has a `Codec::member` or `Codec::method(...)` sequence where
/// `Codec` resolves in `env` or `registry`, and expands it into `out`.
///
/// Returns `Ok(Some(new_index))` if consumed, or `Ok(None)` if `tokens[i]` is not a codec path.
pub(crate) fn try_expand_codec_path_in_tokens<F>(
    tokens: &[Token],
    i: usize,
    env: &BTreeMap<String, ComptimeValue>,
    registry: &ExpansionRegistry<'_>,
    codec_bindings: &BTreeMap<String, CodecParamBinding>,
    out: &mut Vec<Token>,
    mut expand_arg_slice: F,
) -> Result<Option<usize>, ParseError>
where
    F: FnMut(&[Token], &mut Vec<Token>) -> Result<(), ParseError>,
{
    let TokenKind::Ident(ref head) = tokens[i].kind else {
        return Ok(None);
    };
    if i + 3 >= tokens.len() {
        return Ok(None);
    }
    if tokens[i + 1].kind != TokenKind::Colon || tokens[i + 2].kind != TokenKind::Colon {
        return Ok(None);
    }
    let TokenKind::Ident(ref member) = tokens[i + 3].kind else {
        return Ok(None);
    };
    let Some(codec) = resolve_codec(head, env, registry) else {
        return Ok(None);
    };
    let span = tokens[i].span;

    // Method call `W::method(...)`
    if i + 4 < tokens.len() && tokens[i + 4].kind == TokenKind::LParen {
        let qname = format!("{}::{member}", codec.name);
        let Some(method_def) = registry.items.lookup_fn(&qname) else {
            return Err(ParseError::new(
                tokens[i + 3].span,
                format!("codec `{}` has no method `{member}`", codec.name),
            ));
        };

        // Find matching `)` and split call arguments at top-level commas.
        let (arg_slices, close_idx) = split_call_args_tokens(tokens, i + 4)?;

        // Check if first argument is a codec-expanded buffer parameter needing auto-companion injection.
        let mut injected_companions: Option<&[String]> = None;
        if let Some(first_arg) = arg_slices.first()
            && first_arg.len() == 1
            && let TokenKind::Ident(ref buf_name) = first_arg[0].kind
            && let Some(binding) = codec_bindings.get(buf_name)
            && binding.codec_name == codec.name
            && !binding.companion_names.is_empty()
            && arg_slices.len() + binding.companion_names.len() == method_def.params.len()
        {
            injected_companions = Some(&binding.companion_names);
        }

        // Emit `CodecName :: method ( <arg0> [, companions...], <rest...> )`
        out.push(Token {
            kind: TokenKind::Ident(codec.name.clone()),
            span,
        });
        out.push(Token {
            kind: TokenKind::Colon,
            span,
        });
        out.push(Token {
            kind: TokenKind::Colon,
            span,
        });
        out.push(Token {
            kind: TokenKind::Ident(member.clone()),
            span: tokens[i + 3].span,
        });
        out.push(Token {
            kind: TokenKind::LParen,
            span: tokens[i + 4].span,
        });
        for (ai, arg_toks) in arg_slices.iter().enumerate() {
            if ai > 0 {
                out.push(Token {
                    kind: TokenKind::Comma,
                    span,
                });
            }
            expand_arg_slice(arg_toks, out)?;
            if ai == 0
                && let Some(comps) = injected_companions
            {
                for cname in comps {
                    out.push(Token {
                        kind: TokenKind::Comma,
                        span,
                    });
                    out.push(Token {
                        kind: TokenKind::Ident(cname.clone()),
                        span,
                    });
                }
            }
        }
        out.push(Token {
            kind: TokenKind::RParen,
            span: tokens[close_idx].span,
        });
        return Ok(Some(close_idx + 1));
    }

    // Associated constant/type `W::storage`, `W::group_size`, `W::elems_per_word`, `W::num_companions`
    let val = eval_codec_assoc(&codec.name, member, registry, tokens[i + 3].span)?;
    push_comptime_value_tokens(&val, span, out);
    Ok(Some(i + 4))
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

fn split_call_args_tokens(
    tokens: &[Token],
    lparen_idx: usize,
) -> Result<(Vec<&[Token]>, usize), ParseError> {
    let open_span = tokens[lparen_idx].span;
    let mut i = lparen_idx + 1;
    let mut paren_depth = 1usize;
    let mut bracket_depth = 0usize;
    let mut brace_depth = 0usize;
    let mut arg_start = i;
    let mut args = Vec::new();
    while i < tokens.len() && paren_depth > 0 {
        match tokens[i].kind {
            TokenKind::LParen => paren_depth += 1,
            TokenKind::RParen => {
                paren_depth -= 1;
                if paren_depth == 0 {
                    if i > arg_start {
                        args.push(&tokens[arg_start..i]);
                    }
                    return Ok((args, i));
                }
            }
            TokenKind::LBracket => bracket_depth += 1,
            TokenKind::RBracket => bracket_depth = bracket_depth.saturating_sub(1),
            TokenKind::LBrace => brace_depth += 1,
            TokenKind::RBrace => brace_depth = brace_depth.saturating_sub(1),
            TokenKind::Comma if paren_depth == 1 && bracket_depth == 0 && brace_depth == 0 => {
                args.push(&tokens[arg_start..i]);
                arg_start = i + 1;
            }
            TokenKind::Eof => {
                return Err(ParseError::new(
                    open_span,
                    "unterminated `(` in codec method call",
                ));
            }
            _ => {}
        }
        i += 1;
    }
    Err(ParseError::new(
        open_span,
        "unterminated `(` in codec method call",
    ))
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
