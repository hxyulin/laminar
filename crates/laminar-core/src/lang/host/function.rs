//! Host statements, control flow and nonescaping callbacks.

use super::{
    Device, F32Input, FunctionHead, OpenDevice, OutputShape,
    buffer::{self, BufferCall},
    scalar::{Expr, Scope},
    value::{Dimensions, tensor},
};
use crate::lang::{ParseError, Span, cursor::TokenCursor, lexer::TokenKind as K};
use std::fmt;

#[derive(Debug)]
pub(super) struct Name {
    pub text: String,
    pub span: Span,
}

impl Name {
    pub(super) fn parse(cur: &mut TokenCursor<'_>, what: &str) -> Result<Self, ParseError> {
        let (text, span) = cur.expect_ident(what)?;
        Ok(Self { text, span })
    }
}

#[derive(Debug)]
pub(super) struct Argument {
    pub name: Name,
    pub borrowed: bool,
}

#[derive(Debug)]
pub(super) struct Callback {
    // The first slots are the element parameters, followed by visible scalars.
    // A bare function item is represented by a call on the element slots.
    pub scope: Vec<(String, Span)>,
    pub body: Expr,
    pub named: bool,
}

#[derive(Debug)]
pub(super) struct Call {
    pub output: Option<Name>,
    pub submit: bool,
    pub primitive: Option<super::IntegerPrimitive>,
    pub second: Option<Name>,
    pub receiver: Option<Name>,
    pub target: Name,
    pub arguments: Vec<Argument>,
    pub callback: Option<Callback>,
}

#[derive(Debug)]
pub(super) struct Function {
    pub name: String,
    pub span: Span,
    pub borrowed: Option<Name>,
    pub inputs: Vec<F32Input>,
    pub scalars: Vec<(String, Span)>,
    pub counts: Vec<(String, Span)>,
    pub dynamic_result: bool,
    pub outputs: Vec<OutputShape>,
    pub body: Vec<Stmt>,
}

#[derive(Debug)]
pub(super) enum Stmt {
    Open(Name, OpenDevice, Option<Name>),
    Queue(Name, Name),
    Upload(Name, Name, Name),
    Download(Option<Name>, Name, Name),
    WithThreads(Name, Bound),
    Split(Name, Name, Name, Bound),
    Combine(Name, Name, Name),
    Discover(Name),
    Read(Name, Name),
    Slice(Name, Name, Bound, Bound),
    Bind(Name, Name),
    Buffer(Box<BufferCall>),
    Zeros(Name, Name, Option<Name>),
    Call(Call),
    Assign(Name, Call),
    Join(Name, Option<Name>),
    Return(Name, Option<Name>),
    If(Condition, Vec<Stmt>, Vec<Stmt>),
    For(Name, Bound, Vec<Stmt>),
}

#[derive(Debug)]
pub(super) enum Bound {
    Literal(u32),
    Name(Name),
    Len(Name),
}

impl Bound {
    pub(super) fn parse(cur: &mut TokenCursor<'_>, what: &str) -> Result<Self, ParseError> {
        if matches!(cur.peek().kind, K::Int(_)) {
            Ok(Self::Literal(cur.expect_u32(what)?))
        } else {
            let name = Name::parse(cur, what)?;
            if cur.at(&K::Dot) && cur.peek_next().kind != K::Dot {
                cur.bump();
                cur.expect_keyword("len")?;
                empty_args(cur)?;
                Ok(Self::Len(name))
            } else {
                Ok(Self::Name(name))
            }
        }
    }
}

impl fmt::Display for Bound {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Literal(n) => write!(f, "{n}"),
            Self::Name(n) => f.write_str(&n.text),
            Self::Len(n) => write!(f, "{}.len()", n.text),
        }
    }
}

#[derive(Debug)]
pub(super) struct Condition {
    pub left: Operand,
    pub op: K,
    pub right: K,
    pub span: Span,
}

#[derive(Debug)]
pub(super) enum Operand {
    Name(Name),
    Len(Name),
    Threads(Name),
    MaxBuffer(Name),
    Parallelism,
    Classes(Option<String>),
    Affinity,
    CoreTopology,
}

fn constructor(cur: &mut TokenCursor<'_>) -> Result<OpenDevice, ParseError> {
    let (family, span) = cur.expect_ident("Cpu or Gpu")?;
    cur.bump_colon_colon()?;
    cur.expect_keyword("new")?;
    cur.expect(&K::LParen)?;
    let device = match family.as_str() {
        "Cpu" => Device::Cpu,
        "Gpu" => Device::Gpu(cur.expect_u32("GPU ordinal")?),
        _ => {
            return Err(ParseError::new(
                span,
                "expected Cpu::new() or Gpu::new(ordinal)",
            ));
        }
    };
    cur.expect(&K::RParen)?;
    Ok(OpenDevice { device, span })
}

fn dimensions(input: &F32Input) -> Dimensions {
    Dimensions {
        first: (input.length, input.length_span),
        columns: input.columns,
    }
}

/// Output rows, output columns and shared inner dimension for (M,K) × (K,N).
pub(super) fn product_axes(inputs: &[F32Input]) -> Option<[(char, Span); 3]> {
    let [left, right] = inputs else {
        return None;
    };
    let inner = left.columns?;
    let columns = right.columns?;
    (inner.0 == right.length && columns.0 != left.length).then_some([
        (left.length, left.length_span),
        columns,
        inner,
    ])
}

fn result_domain(inputs: &[F32Input]) -> Dimensions {
    if let Some([first, column, _]) = product_axes(inputs) {
        Dimensions {
            first,
            columns: Some(column),
        }
    } else {
        dimensions(&inputs[0])
    }
}

fn check_inputs(inputs: &[F32Input], borrowed: bool) -> Result<(), ParseError> {
    if !borrowed && product_axes(inputs).is_some() {
        return Ok(());
    }
    let expected = dimensions(&inputs[0]);
    for input in &inputs[1..] {
        let shape = dimensions(input);
        if let Some(site) = shape.mismatch(&expected) {
            return Err(ParseError::new(
                site,
                format!(
                    "expected shared dimension `{expected}` declared at {}, found `{shape}`",
                    expected.first.1
                ),
            ));
        }
    }
    Ok(())
}

fn tensor_input(
    cur: &mut TokenCursor<'_>,
    param: Name,
    borrowed: bool,
) -> Result<F32Input, ParseError> {
    if borrowed {
        cur.expect(&K::Amp)?;
    }
    let shape = tensor(cur)?;
    Ok(F32Input {
        element: crate::dsl::ScalarType::F32,
        name: param.text,
        span: param.span,
        length: shape.first.0,
        length_span: shape.first.1,
        columns: shape.columns,
    })
}

// Only owned entries may return a tensor whose length is determined at runtime.
fn result_shape(
    cur: &mut TokenCursor<'_>,
    input: &Dimensions,
    borrowed: bool,
) -> Result<(OutputShape, bool), ParseError> {
    if matches!(&cur.peek_at(2).kind, K::Ident(s) if s == "_") {
        cur.expect_keyword("f32")?;
        cur.expect(&K::LBracket)?;
        if borrowed {
            return Err(ParseError::new(
                cur.peek().span,
                "borrowed helpers must preserve the input dimension",
            ));
        }
        if input.columns.is_some() {
            return Err(ParseError::new(
                cur.peek().span,
                "matrix results must preserve both input dimensions",
            ));
        }
        cur.expect_keyword("_")?;
        cur.expect(&K::RBracket)?;
        return Ok((OutputShape::Full, true));
    }
    let result = tensor(cur)?;
    if !borrowed && let Some((column, _)) = input.columns {
        match (result.first.0, result.columns) {
            (r, None) if r == input.first.0 => return Ok((OutputShape::Rows, false)),
            (c, Some((r, _))) if c == column && r == input.first.0 => {
                return Ok((OutputShape::Transposed, false));
            }
            _ => {}
        }
    }
    if let Some(site) = result.mismatch(input) {
        return Err(ParseError::new(
            site,
            format!(
                "expected result dimension `{input}` bound at {}, found `{result}`",
                input.first.1
            ),
        ));
    }
    Ok((OutputShape::Full, false))
}

fn result_types(
    cur: &mut TokenCursor<'_>,
    input: &Dimensions,
    borrowed: bool,
) -> Result<(Vec<OutputShape>, bool), ParseError> {
    if !cur.at(&K::LParen) {
        let (shape, dynamic) = result_shape(cur, input, borrowed)?;
        return Ok((vec![shape], dynamic));
    }
    cur.bump();
    let (first, a) = result_shape(cur, input, borrowed)?;
    cur.expect(&K::Comma)?;
    let (second, b) = result_shape(cur, input, borrowed)?;
    if a != b {
        return Err(ParseError::new(
            cur.peek().span,
            "both vector results must use the same length",
        ));
    }
    cur.expect(&K::RParen)?;
    Ok((vec![first, second], a))
}

pub(super) fn parse(
    cur: &mut TokenCursor<'_>,
    FunctionHead { name, span, first }: FunctionHead,
) -> Result<Function, ParseError> {
    let mut param = Name {
        text: first.0,
        span: first.1,
    };
    let borrowed = if cur.at(&K::Amp) {
        cur.bump();
        cur.expect_keyword("Device")?;
        cur.expect(&K::Comma)?;
        let dev = param;
        param = Name::parse(cur, "tensor parameter")?;
        cur.expect(&K::Colon)?;
        Some(dev)
    } else {
        None
    };
    let mut inputs: Vec<F32Input> = Vec::new();
    let mut scalars = Vec::new();
    let mut counts = Vec::new();
    loop {
        if cur.at_ident("u32") {
            if inputs.is_empty() || borrowed.is_some() {
                return Err(ParseError::new(
                    param.span,
                    "u32 counts must follow the entry tensor inputs",
                ));
            }
            cur.bump();
            counts.push((param.text, param.span));
        } else if !counts.is_empty() {
            return Err(ParseError::new(
                param.span,
                "u32 counts must be the last parameters",
            ));
        } else if cur.at_ident("f32") && cur.peek_next().kind != K::LBracket {
            if inputs.is_empty() {
                return Err(ParseError::new(
                    param.span,
                    "expected a tensor before scalar arguments",
                ));
            }
            cur.bump();
            scalars.push((param.text, param.span));
        } else {
            if !scalars.is_empty() {
                return Err(ParseError::new(
                    param.span,
                    "tensor arguments must precede f32 scalars",
                ));
            }
            let input = tensor_input(cur, param, borrowed.is_some())?;
            inputs.push(input);
        }
        if !cur.at(&K::Comma) {
            break;
        }
        cur.bump();
        if cur.at(&K::RParen) {
            break;
        }
        param = Name::parse(cur, "parameter")?;
        cur.expect(&K::Colon)?;
    }
    cur.expect(&K::RParen)?;
    cur.expect(&K::Arrow)?;
    cur.expect_keyword("Result")?;
    cur.expect(&K::Lt)?;
    check_inputs(&inputs, borrowed.is_some())?;
    let (outputs, dynamic_result) = result_types(cur, &result_domain(&inputs), borrowed.is_some())?;
    cur.expect(&K::Gt)?;
    let body = if borrowed.is_some() {
        cur.expect(&K::LBrace)?;
        let call = parse_call(cur, None, &scalars)?;
        cur.expect(&K::RBrace)?;
        vec![Stmt::Call(call)]
    } else {
        let body = parse_block(cur, &mut scalars, 0)?;
        check_tails(&body, Some(span))?;
        body
    };
    Ok(Function {
        name,
        span,
        borrowed,
        inputs,
        scalars,
        counts,
        dynamic_result,
        outputs,
        body,
    })
}

pub(super) const MAX_NESTING: usize = 64;

// Read bindings are visible to subsequent callbacks and to nested blocks, but
// cannot leak across a branch or out of a loop.
pub(super) fn parse_block(
    cur: &mut TokenCursor<'_>,
    scalars: &mut Vec<(String, Span)>,
    depth: usize,
) -> Result<Vec<Stmt>, ParseError> {
    if depth > MAX_NESTING {
        return Err(ParseError::new(
            cur.peek().span,
            "host control flow is nested too deeply",
        ));
    }
    cur.expect(&K::LBrace)?;
    let visible = scalars.len();
    let mut body = Vec::new();
    while !cur.at(&K::RBrace) {
        let stmt = if cur.at_ident("let") {
            parse_binding(cur, scalars)?
        } else if cur.at_ident("if") && matches!(cur.peek_next().kind, K::Ident(_)) {
            cur.bump();
            let condition = parse_condition(cur)?;
            let yes = parse_block(cur, scalars, depth + 1)?;
            cur.expect_keyword("else")?;
            let no = parse_block(cur, scalars, depth + 1)?;
            Stmt::If(condition, yes, no)
        } else if cur.at_ident("for") && matches!(cur.peek_next().kind, K::Ident(_)) {
            cur.bump();
            let counter = Name::parse(cur, "loop counter")?;
            cur.expect_keyword("in")?;
            cur.expect(&K::Int(0))?;
            cur.expect(&K::Dot)?;
            cur.expect(&K::Dot)?;
            let bound = Bound::parse(cur, "loop bound")?;
            Stmt::For(counter, bound, parse_block(cur, scalars, depth + 1)?)
        } else if BufferCall::starts(cur) {
            BufferCall::parse(cur)?
        } else if cur.peek_next().kind == K::Eq {
            let name = Name::parse(cur, "assignment target")?;
            cur.expect(&K::Eq)?;
            let call = parse_call(cur, None, scalars)?;
            cur.expect(&K::Question)?;
            cur.expect(&K::Semi)?;
            Stmt::Assign(name, call)
        } else {
            let tail = if cur.at_ident("Ok")
                && cur.peek_next().kind == K::LParen
                && cur.peek_at(2).kind != K::Amp
            {
                cur.bump();
                cur.bump();
                let result = if cur.at(&K::LParen) {
                    let (a, b) = pair(cur)?;
                    Stmt::Return(a, Some(b))
                } else {
                    Stmt::Return(Name::parse(cur, "result tensor")?, None)
                };
                cur.expect(&K::RParen)?;
                result
            } else if method(cur, "download") {
                let (gpu, tensor) = transfer(cur, "download")?;
                Stmt::Download(None, gpu, tensor)
            } else if method(cur, "join") {
                parse_join(cur, None)?
            } else {
                Stmt::Call(parse_call(cur, None, scalars)?)
            };
            body.push(tail);
            break;
        };
        body.push(stmt);
    }
    cur.expect(&K::RBrace)?;
    scalars.truncate(visible);
    Ok(body)
}

// Whether a branch is a statement or a tail expression is known only once the
// surrounding block has been parsed. A loop never consumes a tensor result.
pub(super) fn check_tails(body: &[Stmt], result: Option<Span>) -> Result<(), ParseError> {
    for (i, stmt) in body.iter().enumerate() {
        let tail = result.is_some() && i + 1 == body.len();
        match stmt {
            Stmt::If(condition, yes, no) => {
                let expected = tail.then_some(condition.span);
                check_tails(yes, expected)?;
                check_tails(no, expected)?;
                if tail {
                    return Ok(());
                }
            }
            Stmt::For(_, _, steps) => check_tails(steps, None)?,
            Stmt::Return(name, _)
            | Stmt::Download(None, name, _)
            | Stmt::Join(name, None)
            | Stmt::Call(Call {
                output: None,
                target: name,
                ..
            }) => {
                if tail {
                    return Ok(());
                }
                return Err(ParseError::new(
                    name.span,
                    "a statement block cannot return a tensor",
                ));
            }
            _ => {}
        }
    }
    if let Some(span) = result {
        return Err(ParseError::new(
            span,
            "expected a tensor result from a call, if/else or Ok(tensor)",
        ));
    }
    Ok(())
}

fn pair(cur: &mut TokenCursor<'_>) -> Result<(Name, Name), ParseError> {
    cur.expect(&K::LParen)?;
    let first = Name::parse(cur, "first tensor")?;
    cur.expect(&K::Comma)?;
    let second = Name::parse(cur, "second tensor")?;
    cur.expect(&K::RParen)?;
    Ok((first, second))
}

fn method(cur: &TokenCursor<'_>, name: &str) -> bool {
    cur.peek_next().kind == K::Dot && matches!(&cur.peek_at(2).kind, K::Ident(s) if s == name)
}

fn transfer(cur: &mut TokenCursor<'_>, method: &str) -> Result<(Name, Name), ParseError> {
    let gpu = Name::parse(cur, "GPU executor")?;
    cur.expect(&K::Dot)?;
    cur.expect_keyword(method)?;
    cur.expect(&K::LParen)?;
    cur.expect(&K::Amp)?;
    let tensor = Name::parse(cur, "tensor")?;
    cur.expect(&K::RParen)?;
    Ok((gpu, tensor))
}

fn parse_join(cur: &mut TokenCursor<'_>, output: Option<Name>) -> Result<Stmt, ParseError> {
    let job = Name::parse(cur, "job")?;
    cur.expect(&K::Dot)?;
    cur.expect_keyword("join")?;
    empty_args(cur)?;
    Ok(Stmt::Join(job, output))
}

fn pair_binding(cur: &mut TokenCursor<'_>, scalars: &[(String, Span)]) -> Result<Stmt, ParseError> {
    let (a, b) = pair(cur)?;
    cur.expect(&K::Eq)?;
    if method(cur, "split_at") {
        let owner = Name::parse(cur, "CPU executor")?;
        cur.expect(&K::Dot)?;
        cur.expect_keyword("split_at")?;
        cur.expect(&K::LParen)?;
        let count = Bound::parse(cur, "split point")?;
        cur.expect(&K::RParen)?;
        cur.expect(&K::Question)?;
        cur.expect(&K::Semi)?;
        return Ok(Stmt::Split(a, b, owner, count));
    }
    let mut call = parse_call(cur, Some(a), scalars)?;
    call.second = Some(b);
    cur.expect(&K::Question)?;
    cur.expect(&K::Semi)?;
    Ok(Stmt::Call(call))
}

fn parse_slice(cur: &mut TokenCursor<'_>, binding: Name) -> Result<Stmt, ParseError> {
    let tensor = Name::parse(cur, "tensor to slice")?;
    cur.expect(&K::Dot)?;
    cur.expect_keyword("slice")?;
    cur.expect(&K::LParen)?;
    let start = Bound::parse(cur, "slice start")?;
    cur.expect(&K::Dot)?;
    cur.expect(&K::Dot)?;
    let end = Bound::parse(cur, "slice end")?;
    cur.expect(&K::RParen)?;
    Ok(Stmt::Slice(binding, tensor, start, end))
}

fn parse_binding(
    cur: &mut TokenCursor<'_>,
    scalars: &mut Vec<(String, Span)>,
) -> Result<Stmt, ParseError> {
    cur.expect_keyword("let")?;
    if cur.at(&K::LParen) {
        return pair_binding(cur, scalars);
    }
    let mutable = cur.at_ident("mut") && cur.peek_next().kind != K::Eq;
    if mutable {
        cur.bump();
    }
    let binding = Name::parse(cur, "binding")?;
    cur.expect(&K::Eq)?;
    if mutable && cur.at_ident("zeros") && cur.peek_next().kind == K::Colon {
        return buffer::zeros(cur, binding);
    }
    let stmt = if mutable {
        Stmt::Bind(binding, Name::parse(cur, "initial tensor")?)
    } else if cur.at_ident("Cpu")
        && cur.peek_next().kind == K::Colon
        && matches!(&cur.peek_at(3).kind, K::Ident(s) if s == "with_threads" || s == "combine")
    {
        cur.bump();
        cur.bump_colon_colon()?;
        let (method, _) = cur.expect_ident("CPU constructor")?;
        cur.expect(&K::LParen)?;
        let stmt = if method == "combine" {
            let left = Name::parse(cur, "owned CPU")?;
            cur.expect(&K::Comma)?;
            let right = Name::parse(cur, "owned CPU")?;
            Stmt::Combine(binding, left, right)
        } else {
            Stmt::WithThreads(binding, Bound::parse(cur, "worker count")?)
        };
        cur.expect(&K::RParen)?;
        stmt
    } else if cur.at_ident("Gpu")
        && cur.peek_next().kind == K::Colon
        && matches!(&cur.peek_at(3).kind, K::Ident(s) if s == "list")
    {
        cur.bump();
        cur.bump_colon_colon()?;
        cur.expect_keyword("list")?;
        empty_args(cur)?;
        Stmt::Discover(binding)
    } else if cur.peek_next().kind == K::Colon {
        Stmt::Open(binding, constructor(cur)?, None)
    } else if cur.peek_next().kind == K::LBracket {
        let list = Name::parse(cur, "adapter list")?;
        cur.expect(&K::LBracket)?;
        let index = cur.expect_u32("GPU ordinal")?;
        cur.expect(&K::RBracket)?;
        cur.expect(&K::Dot)?;
        cur.expect_keyword("open")?;
        empty_args(cur)?;
        Stmt::Open(
            binding,
            OpenDevice {
                device: Device::Gpu(index),
                span: list.span,
            },
            Some(list),
        )
    } else if method(cur, "slice") {
        parse_slice(cur, binding)?
    } else if method(cur, "upload") {
        let (gpu, tensor) = transfer(cur, "upload")?;
        Stmt::Upload(binding, gpu, tensor)
    } else if method(cur, "download") {
        let (gpu, tensor) = transfer(cur, "download")?;
        Stmt::Download(Some(binding), gpu, tensor)
    } else if method(cur, "queue") {
        let gpu = Name::parse(cur, "GPU executor")?;
        cur.expect(&K::Dot)?;
        cur.expect_keyword("queue")?;
        empty_args(cur)?;
        Stmt::Queue(binding, gpu)
    } else if method(cur, "join") {
        parse_join(cur, Some(binding))?
    } else if cur.at_ident("read_one")
        && cur.peek_next().kind == K::LParen
        // A borrowed helper named read_one takes a device and at least one tensor.
        && cur.peek_at(4).kind != K::Comma
    {
        cur.bump();
        cur.bump();
        cur.expect(&K::Amp)?;
        let tensor = Name::parse(cur, "tensor for read_one")?;
        cur.expect(&K::RParen)?;
        scalars.push((binding.text.clone(), binding.span));
        Stmt::Read(binding, tensor)
    } else {
        Stmt::Call(parse_call(cur, Some(binding), scalars)?)
    };
    if !mutable {
        cur.expect(&K::Question)?;
    }
    cur.expect(&K::Semi)?;
    Ok(stmt)
}

fn empty_args(cur: &mut TokenCursor<'_>) -> Result<(), ParseError> {
    cur.expect(&K::LParen)?;
    cur.expect(&K::RParen)?;
    Ok(())
}

fn parse_condition(cur: &mut TokenCursor<'_>) -> Result<Condition, ParseError> {
    let name = Name::parse(cur, "condition operand")?;
    let span = name.span;
    let left = if name.text == "Cpu" && cur.at_colon_colon() {
        cur.bump_colon_colon()?;
        cur.expect_keyword("info")?;
        empty_args(cur)?;
        cur.expect(&K::Question)?;
        cur.expect(&K::Dot)?;
        let (field, site) = cur.expect_ident("CPU property")?;
        match field.as_str() {
            "parallelism" => Operand::Parallelism,
            "supports_affinity" => Operand::Affinity,
            "has_core_topology" => Operand::CoreTopology,
            "classes" => {
                cur.expect(&K::Dot)?;
                let label = if cur.at_ident("class") {
                    cur.bump();
                    cur.expect(&K::LParen)?;
                    let label = cur.expect_string("class name")?.0;
                    cur.expect(&K::RParen)?;
                    cur.expect(&K::Dot)?;
                    Some(label)
                } else {
                    None
                };
                cur.expect_keyword("len")?;
                empty_args(cur)?;
                Operand::Classes(label)
            }
            _ => return Err(ParseError::new(site, "unknown CPU property")),
        }
    } else if cur.at(&K::Dot) {
        cur.bump();
        let (method, site) = cur.expect_ident("host query")?;
        empty_args(cur)?;
        match method.as_str() {
            "len" => Operand::Len(name),
            "threads" => Operand::Threads(name),
            "info" => {
                cur.expect(&K::Dot)?;
                cur.expect_keyword("max_buffer_length")?;
                Operand::MaxBuffer(name)
            }
            _ => {
                return Err(ParseError::new(
                    site,
                    "expected len(), threads() or info().max_buffer_length",
                ));
            }
        }
    } else {
        Operand::Name(name)
    };
    if matches!(left, Operand::Affinity | Operand::CoreTopology) {
        return Ok(Condition {
            left,
            op: K::EqEq,
            right: K::Int(1),
            span,
        });
    }
    if !matches!(
        cur.peek().kind,
        K::EqEq | K::BangEq | K::Lt | K::Le | K::Gt | K::Ge
    ) {
        return Err(ParseError::new(
            cur.peek().span,
            "expected a comparison operator",
        ));
    }
    let op = cur.bump().kind;
    let right = if matches!(cur.peek().kind, K::Int(_)) {
        cur.bump().kind
    } else {
        let site = cur.peek().span;
        let n = cur.expect_f64_lit("a numeric literal")?;
        if !n.is_finite() || n.abs() > f64::from(f32::MAX) {
            return Err(ParseError::new(
                site,
                "comparison literal exceeds finite f32 range",
            ));
        }
        K::Float(n)
    };
    Ok(Condition {
        left,
        op,
        right,
        span,
    })
}

fn argument(cur: &mut TokenCursor<'_>) -> Result<Argument, ParseError> {
    let borrowed = cur.at(&K::Amp);
    if borrowed {
        cur.bump();
    }
    Ok(Argument {
        name: Name::parse(cur, "argument binding")?,
        borrowed,
    })
}

fn parse_call(
    cur: &mut TokenCursor<'_>,
    output: Option<Name>,
    scalars: &[(String, Span)],
) -> Result<Call, ParseError> {
    let head = Name::parse(cur, "host call or executor")?;
    let mut arity = 0;
    let mut submit = false;
    let mut primitive = None;
    let (receiver, target) = if cur.at(&K::Dot) {
        cur.bump();
        let method = Name::parse(cur, "run, map, zip or submit")?;
        cur.expect(&K::LParen)?;
        let target = match method.text.as_str() {
            "run" | "submit" => {
                submit = method.text == "submit";
                if submit && output.is_none() {
                    return Err(ParseError::new(
                        method.span,
                        "submit requires a let binding",
                    ));
                }
                let kernel = Name::parse(cur, "kernel name")?;
                cur.expect(&K::Comma)?;
                kernel
            }
            "inclusive_scan" | "exclusive_scan" | "compact" => {
                use super::IntegerPrimitive;
                primitive = Some(match method.text.as_str() {
                    "inclusive_scan" => IntegerPrimitive::InclusiveScan,
                    "exclusive_scan" => IntegerPrimitive::ExclusiveScan,
                    _ => IntegerPrimitive::Compact,
                });
                method
            }
            "map" | "zip" => {
                arity = if method.text == "map" { 1 } else { 2 };
                method
            }
            _ => {
                return Err(ParseError::new(
                    method.span,
                    "expected run, map, zip or submit",
                ));
            }
        };
        (Some(head), target)
    } else {
        cur.expect(&K::LParen)?;
        (None, head)
    };
    let mut arguments = Vec::new();
    let callback = if arity > 0 {
        for _ in 0..arity {
            arguments.push(argument(cur)?);
            cur.expect(&K::Comma)?;
        }
        let callback = parse_callback(cur, arity, scalars)?;
        if cur.at(&K::Comma) {
            cur.bump();
        }
        Some(callback)
    } else {
        while !cur.at(&K::RParen) {
            arguments.push(argument(cur)?);
            if !cur.at(&K::Comma) {
                break;
            }
            cur.bump();
        }
        None
    };
    cur.expect(&K::RParen)?;
    Ok(Call {
        primitive,
        submit,
        output,
        second: None,
        receiver,
        target,
        arguments,
        callback,
    })
}

fn parse_callback(
    cur: &mut TokenCursor<'_>,
    arity: usize,
    scalars: &[(String, Span)],
) -> Result<Callback, ParseError> {
    if !cur.at(&K::Pipe) {
        let (name, span) = cur.expect_ident("named scalar helper or closure")?;
        let args = (0..arity).map(Expr::Param).collect();
        return Ok(Callback {
            scope: vec![],
            body: Expr::Call { name, span, args },
            named: true,
        });
    }
    cur.bump();
    let mut scope: Vec<(String, Span)> = Vec::new();
    for i in 0..arity {
        if i != 0 {
            cur.expect(&K::Comma)?;
        }
        let (name, span) = cur.expect_ident("closure parameter")?;
        if scope.iter().any(|(n, _)| n == &name) {
            return Err(ParseError::new(
                span,
                format!("duplicate closure parameter `{name}`"),
            ));
        }
        scope.push((name, span));
    }
    cur.expect(&K::Pipe)?;
    scope.extend_from_slice(scalars);
    let scope_ref = Scope::Helper(&scope);
    let body = if cur.at(&K::LBrace) {
        cur.bump();
        scope_ref.parse_body(cur)?
    } else {
        scope_ref.parse_expr(cur)?
    };
    Ok(Callback {
        scope,
        body,
        named: false,
    })
}

impl fmt::Display for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "fn {}(", self.name)?;
        let prefix = if let Some(dev) = &self.borrowed {
            write!(f, "{}: &Device, ", dev.text)?;
            "&"
        } else {
            ""
        };
        for (i, input) in self.inputs.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{}: {prefix}f32[{}]", input.name, dimensions(input))?;
        }
        for (name, _) in &self.scalars {
            write!(f, ", {name}: f32")?;
        }
        for (name, _) in &self.counts {
            write!(f, ", {name}: u32")?;
        }
        let domain = result_domain(&self.inputs);
        let field = |shape| match shape {
            OutputShape::Full if self.dynamic_result => "f32[_]".to_owned(),
            OutputShape::Full => format!("f32[{domain}]"),
            OutputShape::Rows => format!("f32[{}]", domain.first.0),
            OutputShape::Transposed => {
                let (column, _) = domain.columns.expect("transpose requires a matrix");
                format!("f32[{column}, {}]", domain.first.0)
            }
            OutputShape::Left | OutputShape::Right => {
                unreachable!("matrix operands cannot be declared result shapes")
            }
        };
        if let [a, b] = self.outputs[..] {
            writeln!(f, ") -> Result<({}, {})> {{", field(a), field(b))?;
        } else {
            writeln!(f, ") -> Result<{}> {{", field(self.outputs[0]))?;
        }
        write_block(f, &self.body, 1)?;
        f.write_str("}")
    }
}

impl fmt::Display for Call {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let call = self;
        match (&call.receiver, &call.callback) {
            (Some(dev), _) if call.primitive.is_some() || call.callback.is_some() => {
                write!(f, "{}.{}(", dev.text, call.target.text)?;
            }
            (Some(dev), None) if call.submit => {
                write!(f, "{}.submit({}, ", dev.text, call.target.text)?;
            }
            (Some(dev), _) => write!(f, "{}.run({}, ", dev.text, call.target.text)?,
            _ => write!(f, "{}(", call.target.text)?,
        }
        for (i, arg) in call.arguments.iter().enumerate() {
            if i != 0 {
                f.write_str(", ")?;
            }
            if arg.borrowed {
                f.write_str("&")?;
            }
            f.write_str(&arg.name.text)?;
        }
        if let Some(callback) = &call.callback {
            f.write_str(", ")?;
            if callback.named {
                let Expr::Call { name, .. } = &callback.body else {
                    unreachable!()
                };
                f.write_str(name)?;
            } else {
                f.write_str("|")?;
                for (i, (name, _)) in callback.scope.iter().take(call.arguments.len()).enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    f.write_str(name)?;
                }
                f.write_str("| ")?;
                Scope::Helper(&callback.scope).write_expr(f, &callback.body, 0)?;
            }
        }
        f.write_str(")")
    }
}

impl fmt::Display for Condition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.left {
            Operand::Name(name) => f.write_str(&name.text)?,
            Operand::Len(name) => write!(f, "{}.len()", name.text)?,
            Operand::Threads(name) => write!(f, "{}.threads()", name.text)?,
            Operand::MaxBuffer(name) => write!(f, "{}.info().max_buffer_length", name.text)?,
            Operand::Parallelism => f.write_str("Cpu::info()?.parallelism")?,
            Operand::Affinity => return f.write_str("Cpu::info()?.supports_affinity"),
            Operand::CoreTopology => return f.write_str("Cpu::info()?.has_core_topology"),
            Operand::Classes(None) => f.write_str("Cpu::info()?.classes.len()")?,
            Operand::Classes(Some(name)) => {
                write!(f, "Cpu::info()?.classes.class({name:?}).len()")?;
            }
        }
        let op = match self.op {
            K::EqEq => "==",
            K::BangEq => "!=",
            K::Lt => "<",
            K::Le => "<=",
            K::Gt => ">",
            K::Ge => ">=",
            _ => unreachable!("checked comparison operator"),
        };
        match self.right {
            K::Int(n) => write!(f, " {op} {n}"),
            K::Float(n) => write!(f, " {op} {n:?}"),
            _ => unreachable!("checked comparison literal"),
        }
    }
}

pub(super) fn write_block(f: &mut fmt::Formatter<'_>, body: &[Stmt], depth: usize) -> fmt::Result {
    let indent = "    ".repeat(depth);
    let devices = body
        .iter()
        .take_while(|s| matches!(s, Stmt::Open(..)))
        .count();
    for (i, stmt) in body.iter().enumerate() {
        if i == devices && devices > 1 {
            writeln!(f)?;
        }
        f.write_str(&indent)?;
        match stmt {
            Stmt::Upload(out, gpu, tensor) => writeln!(
                f,
                "let {} = {}.upload(&{})?;",
                out.text, gpu.text, tensor.text
            )?,
            Stmt::Download(Some(out), gpu, tensor) => writeln!(
                f,
                "let {} = {}.download(&{})?;",
                out.text, gpu.text, tensor.text
            )?,
            Stmt::Download(None, gpu, tensor) => {
                writeln!(f, "{}.download(&{})", gpu.text, tensor.text)?;
            }
            Stmt::Queue(name, gpu) => writeln!(f, "let {} = {}.queue()?;", name.text, gpu.text)?,
            Stmt::WithThreads(name, count) => {
                writeln!(f, "let {} = Cpu::with_threads({count})?;", name.text)?;
            }
            Stmt::Split(a, b, owner, count) => writeln!(
                f,
                "let ({}, {}) = {}.split_at({count})?;",
                a.text, b.text, owner.text
            )?,
            Stmt::Combine(out, a, b) => writeln!(
                f,
                "let {} = Cpu::combine({}, {})?;",
                out.text, a.text, b.text
            )?,
            Stmt::Open(name, open, list) => {
                write!(f, "let {} = ", name.text)?;
                match (open.device, list) {
                    (Device::Cpu, _) => writeln!(f, "Cpu::new()?;")?,
                    (Device::Gpu(index), None) => writeln!(f, "Gpu::new({index})?;")?,
                    (Device::Gpu(index), Some(source)) => {
                        writeln!(f, "{}[{index}].open()?;", source.text)?;
                    }
                }
            }
            Stmt::Discover(name) => writeln!(f, "let {} = Gpu::list()?;", name.text)?,
            Stmt::Read(name, tensor) => {
                writeln!(f, "let {} = read_one(&{})?;", name.text, tensor.text)?;
            }
            Stmt::Slice(name, tensor, start, end) => {
                writeln!(
                    f,
                    "let {} = {}.slice({start}..{end})?;",
                    name.text, tensor.text
                )?;
            }
            Stmt::Buffer(call) => writeln!(f, "{call}")?,
            Stmt::Zeros(name, dim, columns) => {
                write!(f, "let mut {} = zeros::<f32>({}", name.text, dim.text)?;
                if let Some(cols) = columns {
                    write!(f, ", {}", cols.text)?;
                }
                writeln!(f, ")?;")?;
            }
            Stmt::Bind(name, tensor) => writeln!(f, "let mut {} = {};", name.text, tensor.text)?,
            Stmt::Call(call) => {
                if let (Some(a), Some(b)) = (&call.output, &call.second) {
                    writeln!(f, "let ({}, {}) = {call}?;", a.text, b.text)?;
                } else if let Some(out) = &call.output {
                    writeln!(f, "let {} = {call}?;", out.text)?;
                } else {
                    writeln!(f, "{call}")?;
                }
            }
            Stmt::Join(job, Some(out)) => writeln!(f, "let {} = {}.join()?;", out.text, job.text)?,
            Stmt::Join(job, None) => writeln!(f, "{}.join()", job.text)?,
            Stmt::Assign(name, call) => writeln!(f, "{} = {call}?;", name.text)?,
            Stmt::Return(a, Some(b)) => writeln!(f, "Ok(({}, {}))", a.text, b.text)?,
            Stmt::Return(name, None) => writeln!(f, "Ok({})", name.text)?,
            Stmt::If(condition, yes, no) => {
                writeln!(f, "if {condition} {{")?;
                write_block(f, yes, depth + 1)?;
                writeln!(f, "{indent}}} else {{")?;
                write_block(f, no, depth + 1)?;
                writeln!(f, "{indent}}}")?;
            }
            Stmt::For(counter, bound, steps) => {
                writeln!(f, "for {} in 0..{bound} {{", counter.text)?;
                write_block(f, steps, depth + 1)?;
                writeln!(f, "{indent}}}")?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::host::HostProgram;

    fn parse_entry(source: &str) -> Result<Function, ParseError> {
        let tokens = crate::lang::lexer::tokenize(source)?;
        let mut pos = 0;
        let mut cur = TokenCursor::new(&tokens, &mut pos);
        let head = FunctionHead::parse(&mut cur)?;
        let function = parse(&mut cur, head)?;
        cur.expect(&K::Eof)?;
        Ok(function)
    }

    #[test]
    fn matrix_signatures_preserve_ordered_shapes() -> anyhow::Result<()> {
        let entry = "fn main(x: f32[R, C], y: f32[R, C]) -> Result<f32[R, C]> {
    let cpu = Cpu::new()?;
    cpu.zip(&x, &y, |a, b| a + b)
}";
        let helper = "fn twice(d: &Device, x: &f32[A, B]) -> Result<f32[A, B]> {
    d.map(x, |v| v + v)
}";
        for source in [entry, helper] {
            let function = parse_entry(&source.replace(", ", ","))?;
            assert_eq!(function.to_string(), source);
            assert!(function.inputs[0].columns.is_some());
        }
        let mismatch = entry.replace("y: f32[R, C]", "y: f32[R, K]");
        let site = parse_entry(&mismatch).unwrap_err().span;
        assert_eq!(site.col, mismatch.find('K').unwrap() + 1);
        for invalid in [
            entry.replace("y: f32[R, C]", "y: f32[C, R]"),
            entry.replace("y: f32[R, C]", "y: f32[R]"),
            entry.replace("Result<f32[R, C]>", "Result<f32[C, K]>"),
            entry.replace("Result<f32[R, C]>", "Result<f32[_]>"),
            helper.replace("Result<f32[A, B]>", "Result<f32[A]>"),
            helper.replace("Result<f32[A, B]>", "Result<f32[B, A]>"),
        ] {
            assert!(parse_entry(&invalid).is_err(), "{invalid}");
        }
        let swapped = entry.replace("Result<f32[R, C]>", "Result<f32[C, R]>");
        assert_eq!(parse_entry(&swapped)?.to_string(), swapped);
        assert!(HostProgram::parse(&swapped, "main").is_err());
        Ok(())
    }

    #[test]
    fn slice_ranges_and_result_shapes_round_trip() -> anyhow::Result<()> {
        let source = "fn main(x: f32[N], start: u32, end: u32) -> Result<f32[_]> {
    let cpu = Cpu::new()?;
    let full = x.slice(0..N)?;
    let window = full.slice(start..end)?;
    for i in 0..window.len() {
        let suffix = window.slice(i..window.len())?;
    }
    cpu.map(&window, |v| v + v)
}";
        let parsed = parse_entry(&source.replace("..", " .. "))?;
        assert!(parsed.dynamic_result);
        assert_eq!(parsed.to_string(), source);
        let fixed = source.replace("f32[_]", "f32[N]");
        let parsed = parse_entry(&fixed)?;
        assert!(!parsed.dynamic_result);
        assert_eq!(parsed.to_string(), fixed);
        Ok(())
    }

    #[test]
    fn slices_require_explicit_half_open_bounds_and_propagation() {
        let source = "fn main(x: f32[N]) -> Result<f32[N]> { let part = x.slice(0..1)?; Ok(x) }";
        for range in [
            "..1",
            "0..",
            "0..=1",
            "-1..1",
            "0..1.5",
            "0,1",
            "0..4294967296",
            "4294967296..1",
            "0..1..2",
            "0..x.len(1)",
        ] {
            assert!(
                parse_entry(&source.replace("0..1", range)).is_err(),
                "{range}"
            );
        }
        for invalid in [
            source.replace(")?;", ");"),
            source.replace("let part", "let mut part"),
            source.replace("x: f32[N]", "x: f32[_]"),
            source.replace("Result<f32[N]>", "Result<f32[M]>"),
            HELPER.replace("Result<f32[M]>", "Result<f32[_]>"),
        ] {
            assert!(parse_entry(&invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn control_flow_round_trips() -> anyhow::Result<()> {
        let source = "fn main(x: f32[N], gain: f32, steps: u32) -> Result<f32[N]> {
    let mut y = x;
    let adapters = Gpu::list()?;
    if adapters.len() != 0 {
        let gpu = adapters[0].open()?;
        if gpu.info().max_buffer_length >= 4096 {
            gpu.map(&y, |v| v * gain)
        } else {
            Ok(y)
        }
    } else {
        let cpu = Cpu::new()?;
        for i in 0..steps {
            let a = read_one(&y)?;
            if a > -0.25 {
                y = cpu.map(&y, |v| v + a)?;
            } else {
                y = cpu.map(&y, |v| v * gain)?;
            }
        }
        Ok(y)
    }
}";
        for condition in [
            "adapters.len() != 0",
            "x.len() == 0",
            "Cpu::info()?.parallelism > 1",
        ] {
            let src = source.replace("adapters.len() != 0", condition);
            assert_eq!(parse_entry(&src)?.to_string(), src);
        }
        let fixed = source
            .replace("a > -0.25", "cpu.threads() >= 1")
            .replace("0..steps", "0..3");
        assert_eq!(parse_entry(&fixed)?.to_string(), fixed);
        let escaped = source.replace("Ok(y)\n    }\n}", "cpu.map(&y, |v| v + a)\n    }\n}");
        assert!(parse_entry(&escaped).is_err());
        Ok(())
    }

    #[test]
    fn control_flow_requires_well_formed_results_and_bounded_syntax() {
        for body in [
            "if x.len() == 0 { Ok(x) }",
            "if x.len() == 0 { Ok(x) } else { }",
            "for i in 0..1 { Ok(x) } Ok(x)",
            "for i in 1..2 { } Ok(x)",
            "for i in 0..4294967296 { } Ok(x)",
            "let a = read_one(x)?; Ok(x)",
            "let a = read_one(&x); Ok(x)",
            "let g = Gpu::list(); Ok(x)",
            "let g = Gpu::list()?; let d = g[0].open(); Ok(x)",
            "let mut y = x; y = d.map(&y, f); Ok(y)",
            "let mut y = x;",
        ] {
            let src = format!("fn entry(x:f32[N])->Result<f32[N]> {{ {body} }}");
            assert!(parse_entry(&src).is_err(), "{src}");
        }
        let nested = "for i in 0..1 {".repeat(512);
        let source = format!("fn entry(x:f32[N])->Result<f32[N]> {{ {nested}");
        let err = parse_entry(&source).unwrap_err();
        assert!(err.message.contains("nested too deeply"), "{err}");
        for params in [
            "steps:u32, x:f32[N]",
            "x:f32[N], steps:u32, gain:f32",
            "cpu:&Device, x:&f32[N], steps:u32",
        ] {
            let src = format!("fn entry({params})->Result<f32[N]> {{ cpu.map(x, f) }}");
            let err = parse_entry(&src).unwrap_err();
            assert!(err.message.contains("u32 counts"), "{err}");
        }
    }

    const MAP: &str = "kernel twice(x:f32[N])->f32[N] { map i in 0..N { x[i]+x[i] } }";
    const ENTRY: &str = "fn start(data:f32[L])->Result<f32[L]> {
        let gpu = Gpu::new(3)?;
        apply(&gpu, &data)
    }";
    const HELPER: &str = "fn apply(d:&Device, v:&f32[M])->Result<f32[M]> { d.run(twice, v) }";

    #[test]
    fn resolves_forward_calls_and_local_dimensions() {
        let src = format!("{ENTRY}\n{HELPER}\n{MAP}");
        let program = HostProgram::parse(&src, "start").unwrap();
        assert_eq!(program.device(), Device::Gpu(3));
        assert_eq!(program.kernel_name(), "twice");
        let printed = program.to_string();
        assert!(printed.contains("let gpu = Gpu::new(3)?;\n    apply(&gpu, &data)"));
        assert_eq!(
            HostProgram::parse(&printed, "start").unwrap().to_string(),
            printed
        );
        assert!(HostProgram::parse(&src, "apply").is_err());
    }

    #[test]
    fn checks_ownership_and_resolves_local_names() {
        let source = format!("{ENTRY}\n{HELPER}\n{MAP}");
        for (from, to, diagnostic) in [
            ("&gpu", "gpu", "expected `&gpu`"),
            ("&data", "data", "expected `&data`"),
            ("d.run", "gpu.run", "expected `d`"),
            ("twice, v", "twice, &v", "expected `v`"),
            ("Result<f32[L]>", "Result<f32[M]>", "result dimension"),
            ("Gpu::new(3)?", "Gpu::new(3)", "expected `?`"),
            ("Gpu::new(3)", "Gpu::new(4294967296)", "overflows u32"),
            (
                "apply(&gpu, &data)",
                "start(&gpu, &data)",
                "borrowed helper",
            ),
        ] {
            let err = HostProgram::parse(&source.replace(from, to), "start").unwrap_err();
            assert!(err.message.contains(diagnostic), "{to}: {err}");
        }
    }

    #[test]
    fn accepts_trailing_commas_and_rejects_shadowed_bindings() {
        let src = format!("{ENTRY}\n{HELPER}\n{MAP}");
        let commas = src.replace("])->", "],)->");
        assert_eq!(
            HostProgram::parse(&commas, "start").unwrap().kernel_name(),
            "twice"
        );
        for (from, to) in [
            ("data", "L"),
            ("gpu", "L"),
            ("gpu", "data"),
            ("gpu", "apply"),
            ("d:&Device", "M:&Device"),
        ] {
            let err = HostProgram::parse(&src.replace(from, to), "start").unwrap_err();
            assert!(err.message.contains("declared at"), "{to}: {err}");
        }
    }

    #[test]
    fn checks_unselected_helpers_and_unplaced_calls() {
        let src = format!(
            "{MAP}\nfn go(x:f32[N])->Result<f32[N]> {{ let c=Cpu::new()?; c.run(twice,&x) }}"
        );
        assert_eq!(
            HostProgram::parse(&src, "go").unwrap().device(),
            Device::Cpu
        );
        let unused = HELPER.replace("twice", "unknown");
        let err = HostProgram::parse(&format!("{src}\n{unused}"), "go").unwrap_err();
        assert!(err.message.contains("unknown kernel"));
        let bare = src.replace("let c=Cpu::new()?; c.run(twice,&x)", "twice(x)");
        let err = HostProgram::parse(&bare, "go").unwrap_err();
        assert_eq!(err.span.line, 2);
        assert!(err.message.contains("declared at 1:8"));
        assert!(err.message.contains("device.run"));
    }
}
