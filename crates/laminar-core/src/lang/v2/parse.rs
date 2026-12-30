//! Parsers for `.lam` v2 top-level declarations:
//! - `comptime fn`, `fn`, and `uniform fn`
//! - `codec Name { storage, group_size, elems_per_word, companions, fn decode_* }`
//! - Higher-order function type signatures (`[uniform] fn(T, ...) [-> R]`)

use std::collections::BTreeSet;

use super::{
    CodecCompanion, CodecDef, ExpansionRegistry, FnDef, FnKind, FnParam, FnParamType, FnTypeSig,
    eval_comptime::eval_const_u32_tokens, slice_source_inclusive_brace,
};
use crate::lang::{
    ParseError, Span,
    cursor::{TokenCursor, parse_arg_role},
    generics::{is_valid_lam_dtype, skip_attr_tokens},
    lexer::{Token, TokenKind},
};

/// CTA-collective keywords forbidden inside a plain (non-`uniform`) `fn` body.
pub const CTA_ONLY_KEYWORDS: &[&str] = &[
    "sync",
    "block_reduce_sum",
    "block_reduce_max",
    "block_reduce_min",
    "for_uniform",
    "if_uniform",
    "copy_tile",
    "mma_accum",
    "mma_tile",
    "frag_zero",
    "frag_store",
    "async_copy",
    "async_commit",
    "async_wait",
    "pdl_wait",
    "pdl_trigger",
    "shared",
];

fn parse_optional_doc_attrs(cur: &mut TokenCursor<'_>, item: &str) -> Result<String, ParseError> {
    let mut doc = String::new();
    while cur.at(&TokenKind::Hash) {
        let hspan = cur.bump().span;
        cur.expect(&TokenKind::LBracket)?;
        let (attr_name, aspan) = cur.expect_ident("attribute name")?;
        if attr_name != "doc" {
            return Err(ParseError::new(
                aspan,
                format!(
                    "only `#[doc(\"...\")]` is supported on `{item}` definitions (found `#[{attr_name}]`)"
                ),
            ));
        }
        if !doc.is_empty() {
            return Err(ParseError::new(
                hspan,
                format!("duplicate `#[doc(...)]` attribute on `{item}`"),
            ));
        }
        cur.expect(&TokenKind::LParen)?;
        let (text, _) = cur.expect_string("doc string")?;
        cur.expect(&TokenKind::RParen)?;
        cur.expect(&TokenKind::RBracket)?;
        doc = text;
    }
    Ok(doc)
}

fn parse_fn_param_type(cur: &mut TokenCursor<'_>) -> Result<FnParamType, ParseError> {
    let is_ref = if cur.at(&TokenKind::Amp) {
        cur.bump();
        true
    } else {
        false
    };
    let is_mut = if cur.at_ident("mut") {
        cur.bump();
        true
    } else {
        false
    };

    let (base, span) = cur.expect_ident("function parameter type")?;
    if matches!(base.as_str(), "global" | "shared" | "local" | "constant") && cur.at(&TokenKind::Lt)
    {
        cur.bump();
        let (elem, espan) = cur.expect_ident("buffer element type")?;
        if !is_valid_lam_dtype(&elem) {
            return Err(ParseError::new(
                espan,
                format!("unknown buffer element dtype `{elem}`"),
            ));
        }
        cur.expect(&TokenKind::Gt)?;
        return Ok(FnParamType::BufRef {
            space: base,
            elem,
            mutable: is_mut,
        });
    }
    if (base == "frag" || base == "Frag") && cur.at(&TokenKind::Lt) {
        cur.bump();
        let (elem, espan) = cur.expect_ident("fragment element type")?;
        if !is_valid_lam_dtype(&elem) {
            return Err(ParseError::new(
                espan,
                format!("unknown fragment element dtype `{elem}`"),
            ));
        }
        cur.expect(&TokenKind::Comma)?;
        let rows = cur.expect_const_u8("fragment rows")?;
        cur.expect(&TokenKind::Comma)?;
        let cols = cur.expect_const_u8("fragment cols")?;
        cur.expect(&TokenKind::Gt)?;
        return Ok(FnParamType::FragRef {
            elem,
            rows,
            cols,
            mutable: is_mut,
        });
    }

    if !matches!(base.as_str(), "bool" | "str" | "dtype" | "ident") && !is_valid_lam_dtype(&base) {
        return Err(ParseError::new(
            span,
            format!("unknown function parameter type `{base}`"),
        ));
    }

    if is_ref && is_mut {
        Ok(FnParamType::MutScalar(base))
    } else if is_ref {
        Ok(FnParamType::Scalar(base))
    } else if is_mut {
        Err(ParseError::new(
            span,
            format!("use `&mut {base}` for mutable reference parameters"),
        ))
    } else {
        Ok(FnParamType::Scalar(base))
    }
}

/// Parses a function type signature `[uniform] fn(T0, T1) [-> R]` inside a generic header.
pub(in crate::lang) fn parse_fn_type_sig(
    cur: &mut TokenCursor<'_>,
) -> Result<FnTypeSig, ParseError> {
    let is_uniform = if cur.at_ident("uniform") {
        cur.bump();
        true
    } else {
        false
    };
    cur.expect_keyword("fn")?;
    cur.expect(&TokenKind::LParen)?;
    let mut params = Vec::new();
    while !cur.at(&TokenKind::RParen) {
        let pty = parse_fn_param_type(cur)?;
        params.push(pty.canonical_label());
        if cur.at(&TokenKind::Comma) {
            cur.bump();
        } else {
            break;
        }
    }
    cur.expect(&TokenKind::RParen)?;
    let ret = if cur.at(&TokenKind::Arrow) {
        cur.bump();
        let (rty, rspan) = cur.expect_ident("function return type")?;
        if !matches!(rty.as_str(), "bool" | "str" | "dtype" | "ident") && !is_valid_lam_dtype(&rty)
        {
            return Err(ParseError::new(
                rspan,
                format!("unknown function return type `{rty}`"),
            ));
        }
        Some(rty)
    } else {
        None
    };
    Ok(FnTypeSig {
        is_uniform,
        params,
        ret,
    })
}

/// Parses a top-level or codec-scoped `comptime fn`, `fn`, or `uniform fn` definition.
#[expect(
    clippy::too_many_lines,
    reason = "Parses doc attrs, kind prefix, typed params, optional return type, balanced body, and barrier legality."
)]
pub(crate) fn parse_fn_def(
    tokens: &[Token],
    pos: &mut usize,
    src: &str,
) -> Result<FnDef, ParseError> {
    let start_span = tokens[*pos].span;
    let mut cur = TokenCursor::new(tokens, pos);
    let doc = parse_optional_doc_attrs(&mut cur, "fn")?;

    let kind = if cur.at_ident("comptime") {
        cur.bump();
        cur.expect_keyword("fn")?;
        FnKind::Comptime
    } else if cur.at_ident("uniform") {
        cur.bump();
        cur.expect_keyword("fn")?;
        FnKind::Uniform
    } else {
        cur.expect_keyword("fn")?;
        FnKind::Inline
    };

    let (name, name_span) = cur.expect_ident("function name")?;
    cur.expect(&TokenKind::LParen)?;
    let mut params = Vec::new();
    let mut seen = BTreeSet::new();
    while !cur.at(&TokenKind::RParen) {
        let (pname, pspan) = cur.expect_ident("parameter name")?;
        if !seen.insert(pname.clone()) {
            return Err(ParseError::new(
                pspan,
                format!(
                    "duplicate parameter `{pname}` in `{}` `{name}`",
                    kind.as_str()
                ),
            ));
        }
        cur.expect(&TokenKind::Colon)?;
        let pty = parse_fn_param_type(&mut cur)?;
        if kind == FnKind::Comptime && pty.is_by_ref() {
            return Err(ParseError::new(
                pspan,
                format!(
                    "`comptime fn {name}` parameter `{pname}` cannot be a buffer or `&mut` reference"
                ),
            ));
        }
        params.push(FnParam {
            name: pname,
            ty: pty,
        });
        if cur.at(&TokenKind::Comma) {
            cur.bump();
        } else {
            break;
        }
    }
    cur.expect(&TokenKind::RParen)?;

    let ret_type = if cur.at(&TokenKind::Arrow) {
        cur.bump();
        let (rty, rspan) = cur.expect_ident("return type")?;
        if !matches!(rty.as_str(), "bool" | "str" | "dtype" | "ident") && !is_valid_lam_dtype(&rty)
        {
            return Err(ParseError::new(
                rspan,
                format!(
                    "unknown return type `{rty}` on `{}` `{name}`",
                    kind.as_str()
                ),
            ));
        }
        Some(rty)
    } else {
        if kind == FnKind::Comptime {
            return Err(ParseError::new(
                name_span,
                format!(
                    "`comptime fn {name}` must declare an explicit return type (`-> u32`, ...)"
                ),
            ));
        }
        None
    };

    let open_span = cur.expect(&TokenKind::LBrace)?;
    let body_tok_start = *cur.pos;
    let mut depth = 1usize;
    let mut close_span = open_span;
    while depth > 0 {
        let t = cur.bump();
        match t.kind {
            TokenKind::LBrace => depth += 1,
            TokenKind::RBrace => {
                depth -= 1;
                if depth == 0 {
                    close_span = t.span;
                }
            }
            TokenKind::Eof => {
                return Err(ParseError::new(
                    open_span,
                    format!("unterminated body `{{` in `{}` `{name}`", kind.as_str()),
                ));
            }
            _ => {}
        }
    }
    let body_tok_end = (*cur.pos).saturating_sub(1);

    // Static barrier-legality check for plain `fn` bodies at parse time.
    if kind == FnKind::Inline {
        for tok in &tokens[body_tok_start..body_tok_end] {
            if let TokenKind::Ident(kw) = &tok.kind
                && CTA_ONLY_KEYWORDS.contains(&kw.as_str())
            {
                return Err(ParseError::new(
                    tok.span,
                    format!(
                        "CTA-collective construct `{kw}` is not allowed inside plain `fn {name}`; declare it as `uniform fn {name}` instead"
                    ),
                ));
            }
        }
    }

    let source = slice_source_inclusive_brace(src, start_span, close_span)?;
    let body_source = slice_source_inclusive_brace(src, open_span, close_span)?;
    Ok(FnDef {
        kind,
        doc,
        name,
        params,
        ret_type,
        body_source,
        source,
        start_line: start_span.line,
        body_start_line: open_span.line,
    })
}

/// Parses a top-level `codec <Name> { ... }` declaration.
#[expect(
    clippy::too_many_lines,
    reason = "Parses codec fields (storage, group_size, elems_per_word, companions) and associated methods."
)]
pub(crate) fn parse_codec_def(
    tokens: &[Token],
    pos: &mut usize,
    src: &str,
    registry: &ExpansionRegistry<'_>,
) -> Result<CodecDef, ParseError> {
    let start_span = tokens[*pos].span;
    let mut cur = TokenCursor::new(tokens, pos);
    let doc = parse_optional_doc_attrs(&mut cur, "codec")?;
    cur.expect_keyword("codec")?;
    let (name, name_span) = cur.expect_ident("codec name")?;
    let open_span = cur.expect(&TokenKind::LBrace)?;

    let mut storage: Option<String> = None;
    let mut group_size: Option<u32> = None;
    let mut elems_per_word: Option<u32> = None;
    let mut companions: Vec<CodecCompanion> = Vec::new();
    let mut seen_companions = false;
    let mut methods: Vec<FnDef> = Vec::new();
    let mut method_names: BTreeSet<String> = BTreeSet::new();

    while !cur.at(&TokenKind::RBrace) {
        if cur.peek().kind == TokenKind::Eof {
            return Err(ParseError::new(
                open_span,
                format!("unterminated `codec {name}` body"),
            ));
        }

        // Check for an associated method (`#[doc(...)]`, `fn`, `uniform fn`, `comptime fn`).
        let kw_pos = skip_attr_tokens(tokens, *cur.pos);
        if super::is_fn_def_at(tokens, kw_pos) {
            let method = parse_fn_def(tokens, cur.pos, src)?;
            if !method_names.insert(method.name.clone()) {
                return Err(ParseError::new(
                    Span {
                        line: method.start_line.max(1),
                        col: 1,
                    },
                    format!("duplicate method `{}` in `codec {name}`", method.name),
                ));
            }
            methods.push(method);
            continue;
        }

        let (field, fspan) = cur.expect_ident("codec field or method")?;
        cur.expect(&TokenKind::Colon)?;
        match field.as_str() {
            "storage" => {
                if storage.is_some() {
                    return Err(ParseError::new(
                        fspan,
                        format!("duplicate `storage` field in `codec {name}`"),
                    ));
                }
                let (ty, tspan) = cur.expect_ident("codec storage dtype")?;
                if !is_valid_lam_dtype(&ty) {
                    return Err(ParseError::new(
                        tspan,
                        format!("unknown codec storage dtype `{ty}`"),
                    ));
                }
                storage = Some(ty);
            }
            "group_size" => {
                if group_size.is_some() {
                    return Err(ParseError::new(
                        fspan,
                        format!("duplicate `group_size` field in `codec {name}`"),
                    ));
                }
                let v = eval_const_u32_tokens(&mut cur, registry, "codec group_size")?;
                if v == 0 {
                    return Err(ParseError::new(fspan, "codec `group_size` must be >= 1"));
                }
                group_size = Some(v);
            }
            "elems_per_word" => {
                if elems_per_word.is_some() {
                    return Err(ParseError::new(
                        fspan,
                        format!("duplicate `elems_per_word` field in `codec {name}`"),
                    ));
                }
                let v = eval_const_u32_tokens(&mut cur, registry, "codec elems_per_word")?;
                if v == 0 {
                    return Err(ParseError::new(
                        fspan,
                        "codec `elems_per_word` must be >= 1",
                    ));
                }
                elems_per_word = Some(v);
            }
            "companions" => {
                if seen_companions {
                    return Err(ParseError::new(
                        fspan,
                        format!("duplicate `companions` field in `codec {name}`"),
                    ));
                }
                seen_companions = true;
                cur.expect(&TokenKind::LParen)?;
                let mut seen_comp_names = BTreeSet::new();
                while !cur.at(&TokenKind::RParen) {
                    let (role_kw, rspan) =
                        cur.expect_ident("companion buffer role (`weight`, `meta`, `act`, ...)")?;
                    let role = parse_arg_role(&role_kw, rspan)?;
                    let (cname, cspan) = cur.expect_ident("companion parameter name")?;
                    if !seen_comp_names.insert(cname.clone()) {
                        return Err(ParseError::new(
                            cspan,
                            format!("duplicate companion `{cname}` in `codec {name}`"),
                        ));
                    }
                    cur.expect(&TokenKind::Colon)?;
                    let (enc, espan) = cur.expect_ident("companion dtype")?;
                    if !is_valid_lam_dtype(&enc) {
                        return Err(ParseError::new(
                            espan,
                            format!("unknown companion dtype `{enc}` in `codec {name}`"),
                        ));
                    }
                    companions.push(CodecCompanion {
                        role,
                        name: cname,
                        encoding: enc,
                    });
                    if cur.at(&TokenKind::Comma) {
                        cur.bump();
                    } else {
                        break;
                    }
                }
                cur.expect(&TokenKind::RParen)?;
            }
            other => {
                return Err(ParseError::new(
                    fspan,
                    format!(
                        "unknown `codec {name}` field `{other}`; expected `storage`, `group_size`, `elems_per_word`, `companions`, or `fn`"
                    ),
                ));
            }
        }
        if cur.at(&TokenKind::Comma) || cur.at(&TokenKind::Semi) {
            cur.bump();
        }
    }

    let close_span = cur.expect(&TokenKind::RBrace)?;
    let Some(storage) = storage else {
        return Err(ParseError::new(
            name_span,
            format!("`codec {name}` is missing required field `storage: <dtype>,`"),
        ));
    };

    let source = slice_source_inclusive_brace(src, start_span, close_span)?;
    Ok(CodecDef {
        doc,
        name,
        storage,
        group_size: group_size.unwrap_or(1),
        elems_per_word: elems_per_word.unwrap_or(1),
        companions,
        methods,
        source,
        start_line: start_span.line,
    })
}
