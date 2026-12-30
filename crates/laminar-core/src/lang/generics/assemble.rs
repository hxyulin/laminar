//! Plan the layout of a template and the meaning of its codec parameters and
//! paths. The plan holds token positions. Rust builds the kernel tokens.

use std::{collections::BTreeMap, ops::Range};

use super::{
    super::v2::inline::{CodecParamBinding, expand_codec_param_list_tokens},
    ComptimeEnv, ComptimeValue, ExpansionRegistry, KernelTemplateDef, ParseError, Span, Token,
    TokenKind as K, expand_token_slice, is_generic_kernel_at, skip_attr_tokens,
};

/// Codecs visible to a template.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodecScope<'a> {
    /// Names of the declared codecs.
    pub codecs: &'a [&'a str],
    /// Parameters bound to a codec, each with the codec name. A binding hides
    /// a codec with the same name even when its own codec is unknown.
    pub aliases: &'a [(&'a str, &'a str)],
}

/// A method declared by a codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodecMethod<'a> {
    /// Name of the declaring codec.
    pub codec: &'a str,
    /// Name of the method without the codec.
    pub name: &'a str,
    /// Number of declared parameters.
    pub params: usize,
}

/// A kernel parameter that was declared with a codec as its type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodecBuffer<'a> {
    /// Name of the kernel parameter.
    pub name: &'a str,
    /// Name of its codec.
    pub codec: &'a str,
    /// Number of companion buffers passed alongside it.
    pub companions: usize,
}

/// Source of the documentation on an exported kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocSource {
    /// Keep the `doc` attributes of the template.
    Template,
    /// The export supplies its own text, which replaces them.
    Export,
}

/// One step of assembling an exported kernel. No token slice includes EOF.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AssemblyRequest<'a> {
    /// Find the parts of a template definition.
    Template(&'a [Token], DocSource),
    /// Split an expanded parameter list and find the codec parameters.
    Params(&'a [Token], CodecScope<'a>),
    /// Resolve every `Codec::member` path in a slice.
    Paths {
        /// Template tokens before expansion.
        tokens: &'a [Token],
        /// Codecs visible at this point.
        scope: CodecScope<'a>,
        /// Methods of all declared codecs.
        methods: &'a [CodecMethod<'a>],
        /// Codec parameters of the current kernel.
        buffers: &'a [CodecBuffer<'a>],
    },
    /// Look up an associated constant.
    Member(&'a str),
}

/// A leading template attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TemplateAttribute {
    /// Position after the closing bracket. The next attribute starts here.
    pub end: usize,
    /// Whether to emit it.
    pub action: AttributeAction,
}

/// What to do with a template attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttributeAction {
    /// Expand it in front of the kernel.
    Keep,
    /// Leave it out because the export has its own documentation.
    Drop,
}

/// Tokens that follow the generic parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemplateParams {
    /// There is no parameter list. The body starts at this position.
    Absent(usize),
    /// Positions of the enclosing parentheses. The body follows them.
    List {
        /// Opening parenthesis.
        open: usize,
        /// Matching closing parenthesis.
        close: usize,
    },
    /// The parenthesis at this position never closes. Report it only after
    /// expanding the attributes, whose errors come first.
    Unterminated(usize),
}

/// Parts of a generic kernel definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemplatePlan {
    /// Leading attributes in source order.
    pub attributes: Vec<TemplateAttribute>,
    /// Position of `kernel`.
    pub keyword: usize,
    /// Parameter list and the start of the body.
    pub params: TemplateParams,
}

/// One nonempty entry of a parameter list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodecParam {
    /// Tokens between the separating commas.
    pub tokens: Range<usize>,
    /// Position of the colon and index of the codec. `None` copies the entry.
    pub codec: Option<(usize, usize)>,
}

/// A path whose first name resolves to a codec.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodecPath {
    /// Position of the first name.
    pub at: usize,
    /// Index of the codec in the request.
    pub codec: usize,
    /// How to expand the path.
    pub form: CodecPathForm,
}

/// Form of a codec path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodecPathForm {
    /// An associated constant.
    Constant,
    /// A call to a declared method.
    Call {
        /// Position of the closing parenthesis.
        close: usize,
        /// Tokens of each argument.
        args: Vec<Range<usize>>,
        /// Pass the companions of the first argument directly after it.
        companions: bool,
    },
    /// The codec does not declare the method.
    MissingMethod,
    /// The argument list never closes.
    Unterminated,
}

/// An associated constant of a codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodecMember {
    /// Type of the primary buffer.
    Storage,
    /// Elements in one quantization group.
    GroupSize,
    /// Elements in one storage word.
    ElemsPerWord,
    /// Number of companion buffers.
    NumCompanions,
}

/// Reply to an [`AssemblyRequest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssemblyDecision {
    /// Parts of the template.
    Template(TemplatePlan),
    /// The token at this position does not start a generic kernel. It may be
    /// the position of the missing EOF token.
    NotTemplate(usize),
    /// Entries of the parameter list.
    Params(Vec<CodecParam>),
    /// Resolved paths in source order. Other paths stay unchanged.
    Paths(Vec<CodecPath>),
    /// The constant, or `None` for an unknown name.
    Member(Option<CodecMember>),
}

/// Injectable planner for template headers, codec parameters and codec paths.
pub type AssemblyPlanner<'a> =
    dyn Fn(AssemblyRequest<'_>) -> Result<AssemblyDecision, ParseError> + 'a;

use AssemblyDecision as Decision;
use AssemblyRequest as Request;

fn is_ident(token: Option<&Token>) -> bool {
    matches!(
        token,
        Some(Token {
            kind: K::Ident(_),
            ..
        })
    )
}

fn is_kind(tokens: &[Token], at: usize, kind: &K) -> bool {
    tokens.get(at).is_some_and(|t| t.kind == *kind)
}

fn is_name(tokens: &[Token], at: usize, name: &str) -> bool {
    matches!(tokens.get(at), Some(Token { kind: K::Ident(s), .. }) if s == name)
}

/// Whether `Name::member` starts here, for any two names.
pub(super) fn codec_path(tokens: &[Token]) -> bool {
    is_ident(tokens.first())
        && is_kind(tokens, 1, &K::Colon)
        && is_kind(tokens, 2, &K::Colon)
        && is_ident(tokens.get(3))
}

impl CodecScope<'_> {
    fn resolve(&self, token: &Token) -> Option<usize> {
        let K::Ident(name) = &token.kind else {
            return None;
        };
        let name = self
            .aliases
            .iter()
            .find(|(alias, _)| alias == name)
            .map_or(name.as_str(), |&(_, codec)| codec);
        self.codecs.iter().position(|codec| *codec == name)
    }
}

impl Decision {
    /// Whether the positions and indices in this reply fit the request. A plan
    /// must account for every token it replaces.
    #[must_use]
    pub fn fits(&self, request: &Request<'_>) -> bool {
        match (request, self) {
            (Request::Template(tokens, doc), Self::Template(plan)) => {
                template_fits(plan, tokens, *doc)
            }
            (Request::Template(tokens, _), Self::NotTemplate(at)) => *at <= tokens.len(),
            (Request::Params(tokens, scope), Self::Params(params)) => {
                params_fit(params, tokens, scope)
            }
            (
                Request::Paths {
                    tokens,
                    scope,
                    buffers,
                    ..
                },
                Self::Paths(paths),
            ) => {
                paths.is_sorted_by(|a, b| a.at < b.at)
                    && paths.iter().all(|path| {
                        path.codec < scope.codecs.len()
                            && tokens.get(path.at..).is_some_and(codec_path)
                            && form_fits(&path.form, tokens, path.at + 4, buffers)
                    })
            }
            (Request::Member(_), Self::Member(_)) => true,
            _ => false,
        }
    }
}

fn template_fits(plan: &TemplatePlan, tokens: &[Token], doc: DocSource) -> bool {
    let mut start = 0;
    for attribute in &plan.attributes {
        let replaced = doc == DocSource::Export && is_name(tokens, start + 2, "doc");
        if !is_kind(tokens, start, &K::Hash)
            || !is_kind(tokens, start + 1, &K::LBracket)
            || attribute.end < start + 2
            || (attribute.action == AttributeAction::Drop) != replaced
        {
            return false;
        }
        start = attribute.end;
    }
    start == plan.keyword
        && is_name(tokens, start, "kernel")
        && is_ident(tokens.get(start + 1))
        && is_kind(tokens, start + 2, &K::Lt)
        && match plan.params {
            TemplateParams::Absent(body) => body > start + 2 && body <= tokens.len(),
            TemplateParams::List { open, close } => {
                open > start + 2
                    && close > open
                    && is_kind(tokens, open, &K::LParen)
                    && is_kind(tokens, close, &K::RParen)
            }
            TemplateParams::Unterminated(open) => {
                open > start + 2 && is_kind(tokens, open, &K::LParen)
            }
        }
}

fn params_fit(params: &[CodecParam], tokens: &[Token], scope: &CodecScope<'_>) -> bool {
    let separators = |range: Range<usize>| {
        tokens
            .get(range)
            .is_some_and(|gap| gap.iter().all(|t| t.kind == K::Comma))
    };
    let mut end = 0;
    for (index, param) in params.iter().enumerate() {
        let range = &param.tokens;
        if range.is_empty()
            || !separators(end..range.start)
            || (index > 0 && end == range.start)
            || param.codec.is_some_and(|(colon, codec)| {
                codec >= scope.codecs.len()
                    || colon <= range.start
                    || colon + 1 >= range.end
                    || !is_kind(tokens, colon, &K::Colon)
                    || !is_ident(tokens.get(colon - 1))
                    || !is_ident(tokens.get(colon + 1))
            })
        {
            return false;
        }
        end = range.end;
    }
    separators(end..tokens.len())
}

fn form_fits(
    form: &CodecPathForm,
    tokens: &[Token],
    open: usize,
    buffers: &[CodecBuffer<'_>],
) -> bool {
    let called = is_kind(tokens, open, &K::LParen);
    let CodecPathForm::Call {
        close,
        args,
        companions,
    } = form
    else {
        return called != (*form == CodecPathForm::Constant);
    };
    // One comma ends every argument except an optional last one.
    let mut next = open + 1;
    for (index, arg) in args.iter().enumerate() {
        let last = index + 1 == args.len() && arg.end == *close && !arg.is_empty();
        if arg.start != next || arg.end < next || !(last || is_kind(tokens, arg.end, &K::Comma)) {
            return false;
        }
        next = if last { arg.end } else { arg.end + 1 };
    }
    let bound = args.first().is_some_and(|arg| {
        arg.len() == 1 && buffers.iter().any(|b| is_name(tokens, arg.start, b.name))
    });
    called && next == *close && is_kind(tokens, *close, &K::RParen) && (!companions || bound)
}

fn reference(request: Request<'_>) -> Decision {
    match request {
        Request::Template(tokens, doc) => plan_template(tokens, doc),
        Request::Params(tokens, scope) => Decision::Params(split_params(tokens, scope)),
        Request::Paths {
            tokens,
            scope,
            methods,
            buffers,
        } => Decision::Paths(
            (0..tokens.len())
                .filter(|&at| codec_path(&tokens[at..]))
                .filter_map(|at| {
                    let codec = scope.resolve(&tokens[at])?;
                    let form = path_form(tokens, at, scope.codecs[codec], methods, buffers);
                    Some(CodecPath { at, codec, form })
                })
                .collect(),
        ),
        Request::Member(name) => Decision::Member(match name {
            "storage" => Some(CodecMember::Storage),
            "group_size" => Some(CodecMember::GroupSize),
            "elems_per_word" => Some(CodecMember::ElemsPerWord),
            "num_companions" => Some(CodecMember::NumCompanions),
            _ => None,
        }),
    }
}

fn plan_template(tokens: &[Token], doc: DocSource) -> Decision {
    // The shared scanners expect a final EOF token.
    let mut terminated = tokens.to_vec();
    terminated.push(Token {
        kind: K::Eof,
        span: tokens.last().map_or(Span { line: 1, col: 1 }, |t| t.span),
    });
    let keyword = skip_attr_tokens(&terminated, 0);
    if !is_generic_kernel_at(&terminated, keyword) {
        return Decision::NotTemplate(keyword);
    }
    let mut attributes = Vec::new();
    let mut start = 0;
    while start < keyword {
        let end = attribute_end(tokens, start);
        let replaced = doc == DocSource::Export && is_name(tokens, start + 2, "doc");
        attributes.push(TemplateAttribute {
            end,
            action: if replaced {
                AttributeAction::Drop
            } else {
                AttributeAction::Keep
            },
        });
        start = end;
    }
    let open = generics_end(tokens, keyword + 3);
    let params = if is_kind(tokens, open, &K::LParen) {
        let mut depth = 0usize;
        tokens[open..]
            .iter()
            .position(|t| {
                match t.kind {
                    K::LParen => depth += 1,
                    K::RParen => depth -= 1,
                    _ => {}
                }
                depth == 0
            })
            .map_or(TemplateParams::Unterminated(open), |len| {
                TemplateParams::List {
                    open,
                    close: open + len,
                }
            })
    } else {
        TemplateParams::Absent(open)
    };
    Decision::Template(TemplatePlan {
        attributes,
        keyword,
        params,
    })
}

fn attribute_end(tokens: &[Token], start: usize) -> usize {
    let mut depth = 1usize;
    let mut i = start + 2;
    while i < tokens.len() && depth > 0 {
        match tokens[i].kind {
            K::LBracket => depth += 1,
            K::RBracket => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    i
}

// A default value can hold a comparison inside parentheses or braces.
fn generics_end(tokens: &[Token], start: usize) -> usize {
    let (mut angle, mut paren, mut brace) = (1usize, 0usize, 0usize);
    let mut i = start;
    while i < tokens.len() && angle > 0 {
        match tokens[i].kind {
            K::LParen => paren += 1,
            K::RParen => paren = paren.saturating_sub(1),
            K::LBrace => brace += 1,
            K::RBrace => brace = brace.saturating_sub(1),
            K::Lt if paren == 0 && brace == 0 => angle += 1,
            K::Gt if paren == 0 && brace == 0 => angle -= 1,
            _ => {}
        }
        i += 1;
    }
    i
}

fn split_params(tokens: &[Token], scope: CodecScope<'_>) -> Vec<CodecParam> {
    let mut params = Vec::new();
    let (mut paren, mut bracket, mut angle) = (0usize, 0usize, 0usize);
    let mut start = 0;
    for i in 0..=tokens.len() {
        match tokens.get(i).map(|t| &t.kind) {
            None => {}
            Some(K::Comma) if paren == 0 && bracket == 0 && angle == 0 => {}
            Some(kind) => {
                match kind {
                    K::LParen => paren += 1,
                    K::RParen => paren = paren.saturating_sub(1),
                    K::LBracket => bracket += 1,
                    K::RBracket => bracket = bracket.saturating_sub(1),
                    K::Lt => angle += 1,
                    K::Gt => angle = angle.saturating_sub(1),
                    _ => {}
                }
                continue;
            }
        }
        if start < i {
            params.push(CodecParam {
                tokens: start..i,
                codec: codec_param(tokens, start..i, scope),
            });
        }
        start = i + 1;
    }
    params
}

// Pattern: `<role> [(mods)] <name>: <codec> [shape...]`
fn codec_param(
    tokens: &[Token],
    entry: Range<usize>,
    scope: CodecScope<'_>,
) -> Option<(usize, usize)> {
    let colon = entry.clone().find(|&i| tokens[i].kind == K::Colon)?;
    if colon == entry.start || colon + 1 == entry.end || !is_ident(tokens.get(colon - 1)) {
        return None;
    }
    Some((colon, scope.resolve(&tokens[colon + 1])?))
}

fn path_form(
    tokens: &[Token],
    at: usize,
    codec: &str,
    methods: &[CodecMethod<'_>],
    buffers: &[CodecBuffer<'_>],
) -> CodecPathForm {
    if !is_kind(tokens, at + 4, &K::LParen) {
        return CodecPathForm::Constant;
    }
    let Some(method) = methods
        .iter()
        .find(|m| m.codec == codec && is_name(tokens, at + 3, m.name))
    else {
        return CodecPathForm::MissingMethod;
    };
    let Some((args, close)) = call_args(tokens, at + 5) else {
        return CodecPathForm::Unterminated;
    };
    let companions = args.first().is_some_and(|arg| {
        arg.len() == 1
            && buffers.iter().any(|b| {
                is_name(tokens, arg.start, b.name)
                    && b.codec == codec
                    && b.companions > 0
                    && args.len() + b.companions == method.params
            })
    });
    CodecPathForm::Call {
        close,
        args,
        companions,
    }
}

fn call_args(tokens: &[Token], start: usize) -> Option<(Vec<Range<usize>>, usize)> {
    let (mut paren, mut bracket, mut brace) = (1usize, 0usize, 0usize);
    let mut start = start;
    let mut args = Vec::new();
    for (i, token) in tokens.iter().enumerate().skip(start) {
        match token.kind {
            K::LParen => paren += 1,
            K::RParen => {
                paren -= 1;
                if paren == 0 {
                    if i > start {
                        args.push(start..i);
                    }
                    return Some((args, i));
                }
            }
            K::LBracket => bracket += 1,
            K::RBracket => bracket = bracket.saturating_sub(1),
            K::LBrace => brace += 1,
            K::RBrace => brace = brace.saturating_sub(1),
            K::Comma if paren == 1 && bracket == 0 && brace == 0 => {
                args.push(start..i);
                start = i + 1;
            }
            _ => {}
        }
    }
    None
}

fn invalid(span: Span) -> ParseError {
    ParseError::new(span, "invalid template assembly decision")
}

impl ExpansionRegistry<'_> {
    fn plan_assembly(&self, request: Request<'_>, span: Span) -> Result<Decision, ParseError> {
        let decision = match self.assembly_planner {
            Some(plan) => plan(request)?,
            None => reference(request),
        };
        if decision.fits(&request) {
            Ok(decision)
        } else {
            Err(invalid(span))
        }
    }

    fn with_codec_scope<T>(&self, env: &ComptimeEnv, run: impl FnOnce(CodecScope<'_>) -> T) -> T {
        let codecs: Vec<_> = self.items.codecs.keys().map(String::as_str).collect();
        let aliases: Vec<_> = env
            .iter()
            .filter_map(|(name, value)| match value {
                ComptimeValue::Codec(codec) => Some((name.as_str(), codec.as_str())),
                _ => None,
            })
            .collect();
        run(CodecScope {
            codecs: &codecs,
            aliases: &aliases,
        })
    }

    /// Entries of a parameter list, with an index into the sorted codecs.
    pub(in crate::lang) fn codec_params(
        &self,
        tokens: &[Token],
        env: &ComptimeEnv,
    ) -> Result<Vec<CodecParam>, ParseError> {
        let Some(first) = tokens.first() else {
            return Ok(Vec::new());
        };
        let decision = self.with_codec_scope(env, |scope| {
            self.plan_assembly(Request::Params(tokens, scope), first.span)
        })?;
        match decision {
            Decision::Params(params) => Ok(params),
            _ => Err(invalid(first.span)),
        }
    }

    /// Codec paths in a slice, with an index into the sorted codecs.
    pub(super) fn codec_paths(
        &self,
        tokens: &[Token],
        env: &ComptimeEnv,
        bindings: &BTreeMap<String, CodecParamBinding>,
        span: Span,
    ) -> Result<Vec<CodecPath>, ParseError> {
        let methods: Vec<_> = self
            .items
            .codec_methods
            .iter()
            .filter_map(|(path, def)| {
                let (codec, name) = path.split_once("::")?;
                Some(CodecMethod {
                    codec,
                    name,
                    params: def.params.len(),
                })
            })
            .collect();
        let buffers: Vec<_> = bindings
            .iter()
            .map(|(name, binding)| CodecBuffer {
                name,
                codec: &binding.codec_name,
                companions: binding.companion_names.len(),
            })
            .collect();
        let decision = self.with_codec_scope(env, |scope| {
            let request = Request::Paths {
                tokens,
                scope,
                methods: &methods,
                buffers: &buffers,
            };
            self.plan_assembly(request, span)
        })?;
        match decision {
            Decision::Paths(paths) => Ok(paths),
            _ => Err(invalid(span)),
        }
    }

    /// Look up an associated constant of a codec.
    pub(in crate::lang) fn codec_member(
        &self,
        name: &str,
        span: Span,
    ) -> Result<Option<CodecMember>, ParseError> {
        match self.plan_assembly(Request::Member(name), span)? {
            Decision::Member(member) => Ok(member),
            _ => Err(invalid(span)),
        }
    }
}

/// Emit the concrete kernel tokens for one export of a template.
pub(super) fn monomorphize_template_tokens(
    tmpl: &KernelTemplateDef,
    env: &ComptimeEnv,
    registry: &ExpansionRegistry<'_>,
    export_name: &str,
    doc_override: Option<&str>,
) -> Result<Vec<Token>, ParseError> {
    let mut tokens = registry.tokenize(&tmpl.source)?;
    let line_offset = tmpl.start_line.saturating_sub(1);
    for token in &mut tokens {
        token.span.line += line_offset;
    }
    let eof = match tokens.pop() {
        Some(token) if token.kind == K::Eof => token,
        _ => return Err(invalid(Span { line: 1, col: 1 })),
    };
    let first = tokens.first().map_or(eof.span, |t| t.span);
    let doc = if doc_override.is_some() {
        DocSource::Export
    } else {
        DocSource::Template
    };
    let plan = match registry.plan_assembly(Request::Template(&tokens, doc), first)? {
        Decision::Template(plan) => plan,
        Decision::NotTemplate(at) => {
            return Err(ParseError::new(
                tokens.get(at).map_or(eof.span, |t| t.span),
                "expected generic kernel template",
            ));
        }
        _ => return Err(invalid(first)),
    };

    let mut out = Vec::with_capacity(tokens.len());
    let unbound = BTreeMap::new();
    if let Some(doc) = doc_override {
        let kinds = [
            K::Hash,
            K::LBracket,
            K::Ident("doc".to_owned()),
            K::LParen,
            K::String(doc.to_owned()),
            K::RParen,
            K::RBracket,
        ];
        out.extend(kinds.map(|kind| Token { kind, span: first }));
    }
    let mut start = 0;
    for TemplateAttribute { end, action } in plan.attributes {
        if action == AttributeAction::Keep {
            expand_token_slice(&tokens[start..end], env, registry, &unbound, &mut out)?;
        }
        start = end;
    }

    let span = tokens[plan.keyword].span;
    out.push(Token {
        kind: K::Ident("kernel".to_owned()),
        span,
    });
    out.push(Token {
        kind: K::Ident(export_name.to_owned()),
        span: tokens[plan.keyword + 1].span,
    });
    push_dimensions(tmpl, span, &mut out);

    // Expand conditional parameters first and keep codec names intact. A codec
    // parameter then becomes its storage buffer and companions. The bindings
    // let `W::decode_*(w, ...)` pass those companions along.
    let mut bindings = BTreeMap::new();
    let body = match plan.params {
        TemplateParams::Absent(body) => body,
        TemplateParams::Unterminated(open) => {
            return Err(ParseError::new(
                tokens[open].span,
                "unterminated template parameter list",
            ));
        }
        TemplateParams::List { open, close } => {
            let mut raw = Vec::new();
            expand_token_slice(&tokens[open + 1..close], env, registry, &unbound, &mut raw)?;
            out.push(tokens[open].clone());
            bindings = expand_codec_param_list_tokens(&raw, env, registry, &mut out)?;
            out.push(tokens[close].clone());
            close + 1
        }
    };
    expand_token_slice(&tokens[body..], env, registry, &bindings, &mut out)?;
    out.push(eof);
    Ok(out)
}

// An export keeps its symbolic dimensions: `<N: dim = 1, K: dim>`.
fn push_dimensions(tmpl: &KernelTemplateDef, span: Span, out: &mut Vec<Token>) {
    if tmpl.dim_params.is_empty() {
        return;
    }
    let mut push = |kind| out.push(Token { kind, span });
    push(K::Lt);
    for (i, param) in tmpl.dim_params.iter().enumerate() {
        if i > 0 {
            push(K::Comma);
        }
        push(K::Ident(param.name.clone()));
        push(K::Colon);
        push(K::Ident("dim".to_owned()));
        if let Some(default) = param.default {
            push(K::Eq);
            push(K::Int(default));
        }
    }
    push(K::Gt);
}
