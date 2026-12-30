//! Checked vector and matrix kernels. Output coordinates are implied by the
//! declared shape so every result has complete, non-overlapping coverage.

use std::fmt;

use super::{
    OutputShape,
    scalar::{Expr, MAX_COMPLEXITY, Scope},
};
#[path = "results.rs"]
mod results;
use crate::{
    dsl::{
        ArgRole, MemLayout, QuantEncoding, ScalarBound, ScalarDomain, ScalarExpr, ScalarIndex,
        ScalarKernelSpec, ScalarStmt, TileParam,
    },
    lang::{ParseError, Span, cursor::TokenCursor, lexer::TokenKind},
};

/// Retain source names for formatting while lowering to a fixed, collision-free ABI.
#[derive(Debug)]
pub(super) struct ValueMap<Spec = ScalarKernelSpec> {
    pub(super) name: String,
    pub(super) span: Span,
    pub(super) spec: Spec,
    pub(super) outputs: Vec<OutputShape>,
    pub(super) scalars: Vec<String>,
    rows: bool,
    epsilon: Option<usize>,
    locals: Vec<(String, Span, Expr)>,
    body: Vec<(Span, Expr)>,
    input: String,
    axes: Vec<Axis>,
}

pub(super) type ParsedMap = ValueMap<()>;

#[derive(Debug)]
pub(super) struct Axis {
    pub dim: String,
    pub index: String,
    site: Span,
}

impl ValueMap {
    pub(super) fn is_rows(&self) -> bool {
        self.rows
    }

    pub(super) fn epsilon(&self) -> Option<usize> {
        self.epsilon
    }

    pub(super) fn is_matrix(&self) -> bool {
        self.axes.len() == 2
    }
}

#[derive(Debug)]
pub(super) struct Dimensions {
    pub first: (char, Span),
    pub columns: Option<(char, Span)>,
}

impl Dimensions {
    pub fn mismatch(&self, expected: &Self) -> Option<Span> {
        if self.first.0 != expected.first.0 {
            return Some(self.first.1);
        }
        match (self.columns, expected.columns) {
            (Some((name, site)), Some((want, _))) if name != want => Some(site),
            (Some((_, site)), None) => Some(site),
            (None, Some(_)) => Some(self.first.1),
            _ => None,
        }
    }

    fn axes(&self) -> impl Iterator<Item = (char, Span)> {
        std::iter::once(self.first).chain(self.columns)
    }
}

impl fmt::Display for Dimensions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.first.0)?;
        if let Some((name, _)) = self.columns {
            write!(f, ", {name}")?;
        }
        Ok(())
    }
}

fn dimension(cur: &mut TokenCursor<'_>) -> Result<(char, Span), ParseError> {
    let (dim, span) = cur.expect_ident("tensor dimension")?;
    if dim.len() != 1 || !dim.as_bytes()[0].is_ascii_uppercase() {
        return Err(ParseError::new(
            span,
            "expected a single uppercase dimension such as `N`",
        ));
    }
    Ok((char::from(dim.as_bytes()[0]), span))
}

pub(super) fn tensor(cur: &mut TokenCursor<'_>) -> Result<Dimensions, ParseError> {
    cur.expect_keyword("f32")?;
    dimensions(cur)
}

pub(super) fn dimensions(cur: &mut TokenCursor<'_>) -> Result<Dimensions, ParseError> {
    cur.expect(&TokenKind::LBracket)?;
    let first = dimension(cur)?;
    let columns = if cur.at(&TokenKind::Comma) {
        cur.bump();
        let second = dimension(cur)?;
        if first.0 == second.0 {
            return Err(ParseError::new(
                second.1,
                format!(
                    "expected distinct matrix dimensions, first `{}` declared at {}",
                    first.0, first.1
                ),
            ));
        }
        Some(second)
    } else {
        None
    };
    cur.expect(&TokenKind::RBracket)?;
    Ok(Dimensions { first, columns })
}

pub(super) fn parse_axes(
    cur: &mut TokenCursor<'_>,
    shape: &Dimensions,
    input: &str,
    input_span: Span,
) -> Result<Vec<Axis>, ParseError> {
    let mut axes: Vec<Axis> = Vec::new();
    for (dim, dim_span) in shape.axes() {
        if !axes.is_empty() {
            cur.expect(&TokenKind::Comma)?;
        }
        let (index, site) = cur.expect_ident("map index")?;
        if index == input || shape.axes().any(|(d, _)| index == d.to_string()) {
            return Err(ParseError::new(
                site,
                format!("map index shadows a binding in the input declared at {input_span}"),
            ));
        }
        if axes.iter().any(|a| a.index == index) {
            return Err(ParseError::new(
                site,
                format!("duplicate map index `{index}`"),
            ));
        }
        cur.expect_keyword("in")?;
        cur.expect(&TokenKind::Int(0))?;
        cur.expect(&TokenKind::Dot)?;
        cur.expect(&TokenKind::Dot)?;
        let (bound, bound_span) = cur.expect_ident("map extent")?;
        if bound != dim.to_string() {
            return Err(ParseError::new(
                bound_span,
                format!("map extent `{bound}` must match `{dim}` declared at {dim_span}"),
            ));
        }
        axes.push(Axis {
            dim: bound,
            index,
            site,
        });
    }
    Ok(axes)
}

fn output_shapes(
    cur: &mut TokenCursor<'_>,
    shape: &Dimensions,
    input_span: Span,
) -> Result<Vec<OutputShape>, ParseError> {
    let tuple = cur.at(&TokenKind::LParen);
    if tuple {
        cur.bump();
    }
    let mut outputs = Vec::new();
    for i in 0..if tuple { 2 } else { 1 } {
        if i > 0 {
            cur.expect(&TokenKind::Comma)?;
        }
        let result = tensor(cur).map_err(|error| {
            ParseError::new(
                error.span,
                format!(
                    "invalid return shape for `f32[{shape}]` declared at {input_span}, {}",
                    error.message
                ),
            )
        })?;
        if shape.columns.is_some() && result.columns.is_none() && result.first.0 == shape.first.0 {
            outputs.push(OutputShape::Rows);
        } else if let Some(site) = result.mismatch(shape) {
            return Err(ParseError::new(
                site,
                format!(
                    "return shape `f32[{result}]` must match `f32[{shape}]` declared at {input_span}"
                ),
            ));
        } else {
            outputs.push(OutputShape::Full);
        }
    }
    if tuple {
        cur.expect(&TokenKind::RParen)?;
    }
    Ok(outputs)
}

pub(super) fn parse(cur: &mut TokenCursor<'_>) -> Result<ParsedMap, ParseError> {
    cur.expect_keyword("kernel")?;
    let (name, span) = cur.expect_ident("kernel name")?;
    cur.expect(&TokenKind::LParen)?;
    let (input, input_span) = cur.expect_ident("input tensor")?;
    cur.expect(&TokenKind::Colon)?;
    let shape = tensor(cur)?;
    for (dim, site) in shape.axes() {
        if dim.to_string() == input {
            return Err(ParseError::new(
                site,
                format!("dimension shadows input declared at {input_span}"),
            ));
        }
    }
    let mut scalars = Vec::new();
    while cur.at(&TokenKind::Comma) {
        cur.bump();
        if cur.at(&TokenKind::RParen) {
            break;
        }
        let (parameter, site) = cur.expect_ident("scalar parameter")?;
        if parameter == input
            || shape.axes().any(|(d, _)| parameter == d.to_string())
            || scalars.contains(&parameter)
        {
            return Err(ParseError::new(
                site,
                format!("duplicate parameter `{parameter}`"),
            ));
        }
        cur.expect(&TokenKind::Colon)?;
        cur.expect_keyword("f32")?;
        scalars.push(parameter);
    }
    cur.expect(&TokenKind::RParen)?;
    cur.expect(&TokenKind::Arrow)?;
    let outputs = output_shapes(cur, &shape, input_span)?;
    cur.expect(&TokenKind::LBrace)?;
    let rows = cur.at_ident("reduce_rows");
    if rows && shape.columns.is_none() {
        return Err(ParseError::new(
            cur.peek().span,
            "reduce_rows requires a matrix input",
        ));
    }
    if !rows && outputs.contains(&OutputShape::Rows) {
        return Err(ParseError::new(
            cur.peek().span,
            format!("map return shape must match `f32[{shape}]` declared at {input_span}"),
        ));
    }
    cur.expect_keyword(if rows { "reduce_rows" } else { "map" })?;
    let axes = parse_axes(cur, &shape, &input, input_span)?;
    for axis in &axes {
        if scalars.contains(&axis.index) {
            return Err(ParseError::new(
                axis.site,
                "axis shadows a scalar parameter",
            ));
        }
    }
    cur.expect(&TokenKind::LBrace)?;
    let mut kernel = ParsedMap {
        name,
        span,
        input,
        axes,
        scalars,
        outputs,
        rows,
        spec: (),
        locals: vec![],
        body: vec![],
        epsilon: None,
    };
    kernel.parse_body(cur).map_err(|e| {
        let bindings = kernel
            .axes
            .iter()
            .map(|a| format!("map index `{}` at {}", a.index, a.site))
            .collect::<Vec<_>>()
            .join(", ");
        ParseError::new(
            e.span,
            format!(
                "{} (input `{}` declared at {input_span}, {bindings})",
                e.message, kernel.input
            ),
        )
    })?;
    cur.expect(&TokenKind::RBrace)?;
    Ok(kernel)
}

impl<T> ValueMap<T> {
    fn scope<'a>(&'a self, params: &'a [String]) -> Scope<'a> {
        Scope::Map {
            input: &self.input,
            axes: &self.axes,
            params,
            rows: self.rows,
        }
    }
}

impl ParsedMap {
    fn parse_body(&mut self, cur: &mut TokenCursor<'_>) -> Result<(), ParseError> {
        let tuple = self.outputs.len() == 2;
        let mut params = self.scalars.clone();
        while cur.at_ident("let") && matches!(cur.peek_next().kind, TokenKind::Ident(_)) {
            cur.bump();
            let (name, span) = cur.expect_ident("kernel local")?;
            if self.locals.len() >= MAX_COMPLEXITY {
                return Err(ParseError::new(span, "too many kernel locals"));
            }
            if name == self.input
                || params.contains(&name)
                || self.axes.iter().any(|a| name == a.index || name == a.dim)
            {
                return Err(ParseError::new(
                    span,
                    format!("local `{name}` shadows a binding"),
                ));
            }
            cur.expect(&TokenKind::Eq)?;
            let value = self.scope(&params).parse_expr(cur)?;
            cur.expect(&TokenKind::Semi)?;
            params.push(name.clone());
            self.locals.push((name, span, value));
        }
        if tuple {
            cur.expect(&TokenKind::LParen)?;
        }
        for i in 0..self.outputs.len() {
            if i != 0 {
                cur.expect(&TokenKind::Comma)?;
            }
            let site = cur.peek().span;
            let expr = self.scope(&params).parse_expr(cur)?;
            self.body.push((site, expr));
        }
        if tuple {
            cur.expect(&TokenKind::RParen)?;
        }
        cur.expect(&TokenKind::RBrace)?;
        Ok(())
    }
}

pub(super) fn current_index() -> ScalarIndex {
    ScalarIndex::Idx1(Box::new(ScalarExpr::Var("i".into())))
}

pub(super) fn input_name(slot: usize) -> String {
    match slot {
        0 => "input".into(),
        1 => "second".into(),
        _ => format!("input{slot}"),
    }
}

pub(super) fn parameters(
    inputs: usize,
    captures: usize,
    outputs: usize,
    rows: bool,
) -> Vec<TileParam> {
    let buffer = |name, role| TileParam::Buffer {
        name,
        role,
        encoding: QuantEncoding::F32,
        read_only: role == ArgRole::ActivationIn,
        layout: MemLayout::RowMajor,
        shape: None,
    };
    let mut params: Vec<_> = (0..inputs)
        .map(|slot| buffer(input_name(slot), ArgRole::ActivationIn))
        .collect();
    params.push(buffer("output".into(), ArgRole::Output));
    if outputs == 2 {
        params.push(buffer("output1".into(), ArgRole::Output));
    }
    params.extend((0..captures).map(|i| TileParam::Scalar {
        name: format!("capture{i}"),
        encoding: QuantEncoding::F32,
    }));
    let sizes: &[&str] = if rows { &["rows", "cols"] } else { &["n"] };
    params.extend(sizes.iter().map(|&name| TileParam::Scalar {
        name: name.into(),
        encoding: QuantEncoding::U32,
    }));
    params
}

pub(super) fn lower(value: ScalarExpr, inputs: usize, captures: usize) -> ScalarKernelSpec {
    ScalarKernelSpec {
        params: parameters(inputs, captures, 1, false),
        domain: ScalarDomain::Map {
            var: "i".into(),
            bound: ScalarBound::Param("n".into()),
        },
        stmts: vec![ScalarStmt::Store {
            buf: "output".into(),
            index: current_index(),
            value,
        }],
    }
}

impl fmt::Display for ValueMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let dims = self
            .axes
            .iter()
            .map(|a| a.dim.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let ty = format!("f32[{dims}]");
        write!(f, "kernel {}({}: {ty}", self.name, self.input)?;
        for name in &self.scalars {
            write!(f, ", {name}: f32")?;
        }
        f.write_str(") -> ")?;
        let tuple = self.outputs.len() == 2;
        if tuple {
            f.write_str("(")?;
        }
        for (i, shape) in self.outputs.iter().enumerate() {
            if i != 0 {
                f.write_str(", ")?;
            }
            match shape {
                OutputShape::Left | OutputShape::Right | OutputShape::Transposed => {
                    unreachable!("value kernels preserve axis order")
                }
                OutputShape::Full => f.write_str(&ty)?,
                OutputShape::Rows => write!(f, "f32[{}]", self.axes[0].dim)?,
            }
        }
        if tuple {
            f.write_str(")")?;
        }
        f.write_str(" {\n    ")?;
        f.write_str(if self.is_rows() {
            "reduce_rows "
        } else {
            "map "
        })?;
        for (i, axis) in self.axes.iter().enumerate() {
            if i != 0 {
                f.write_str(", ")?;
            }
            write!(f, "{} in 0..{}", axis.index, axis.dim)?;
        }
        let multiline = !self.locals.is_empty() || tuple || self.rows;
        f.write_str(if multiline { " {\n        " } else { " { " })?;
        let mut params = self.scalars.clone();
        for (name, _, expr) in &self.locals {
            write!(f, "let {name} = ")?;
            self.scope(&params).write_expr(f, expr, 0)?;
            f.write_str(";\n        ")?;
            params.push(name.clone());
        }
        if tuple {
            f.write_str("(")?;
        }
        for (i, (_, expr)) in self.body.iter().enumerate() {
            if i != 0 {
                f.write_str(", ")?;
            }
            self.scope(&params).write_expr(f, expr, 0)?;
        }
        if tuple {
            f.write_str(")")?;
        }
        f.write_str(if multiline { "\n    }\n}" } else { " }\n}" })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        dsl::KernelBody,
        lang::{host::resolve::Resolver, lexer::tokenize, parse_lam_single},
    };

    fn parse_map(src: &str) -> Result<ValueMap, ParseError> {
        let tokens = tokenize(src)?;
        let mut pos = 0;
        let mut cur = TokenCursor::new(&tokens, &mut pos);
        let map = parse(&mut cur)?;
        cur.expect(&TokenKind::Eof)?;
        let maps = std::collections::BTreeMap::from([(map.name.clone(), map)]);
        let mut checked =
            Resolver::new(&maps, &std::collections::BTreeMap::new(), &[], &[])?.lower_maps(maps)?;
        Ok(checked.pop_first().unwrap().1)
    }

    const MATRIX: &str = "kernel twice(x: f32[R, C]) -> f32[R, C] {
    map r in 0..R, c in 0..C { x[r, c] + x[r, c] }
}";

    #[test]
    fn matrix_format_keeps_axes_and_lowering_uses_the_flat_element() -> anyhow::Result<()> {
        let matrix = parse_map(&MATRIX.replace(", ", ","))?;
        let vector =
            parse_map("kernel twice(x: f32[N]) -> f32[N] { map i in 0..N { x[i]+x[i] } }")?;
        assert_eq!(matrix.to_string(), MATRIX);
        assert!(matrix.is_matrix());
        assert!(!vector.is_matrix());
        assert_eq!(matrix.spec, vector.spec);
        Ok(())
    }

    #[test]
    fn matrix_map_requires_complete_ordered_axes_and_coordinates() {
        for (old, new) in [
            ("R, C", "R, R"),
            ("R, C", "R, C, K"),
            ("-> f32[R, C]", "-> f32[C, R]"),
            ("0..R, c in 0..C", "0..R"),
            ("0..R, c in 0..C", "0..C, c in 0..R"),
            ("c in 0..C", "c in 1..C"),
            ("c in 0..C", "r in 0..C"),
            ("r in 0..R", "C in 0..R"),
            ("c in 0..C", "x in 0..C"),
            ("x[r, c]", "x[c, r]"),
            ("x[r, c]", "x[r, r]"),
            ("x[r, c]", "x[r]"),
            ("x[r, c]", "x[r, c + 1]"),
            ("x[r, c]", "x[r, c, c]"),
            ("x[r, c]", "C(x[r, c])"),
            ("x[r, c]", "c(x[r, c])"),
        ] {
            let src = MATRIX.replace(old, new);
            assert!(parse_map(&src).is_err(), "{src}");
        }
    }

    #[test]
    fn map_has_the_same_ir_as_an_explicit_store() {
        let map = parse_map(
            "kernel mix(output: f32[K]) -> f32[K] {
            map n in 0..K { output[n] + output[n] * output[n] }
        }",
        )
        .unwrap();
        let old = parse_lam_single(
            "kernel mix(act input: f32, out output: f32, param n: u32) {
            map i in 0..n { output[i] = input[i] + input[i] * input[i]; }
        }",
        )
        .unwrap();
        let KernelBody::BlockKernel(block) = old.body else {
            panic!("expected a block kernel")
        };
        assert_eq!(Some(&map.spec), block.scalar_source());
    }

    #[test]
    fn format_preserves_source_names_precedence_and_f32_grouping() {
        let map = parse_map(
            "kernel a(src:f32[K],)->f32[K]{map j in 0..K {
            (src[j]+src[j]) * (src[j] * src[j]) + (src[j]+src[j])
        }}",
        )
        .unwrap();
        let canonical = map.to_string();
        assert_eq!(
            canonical,
            "kernel a(src: f32[K]) -> f32[K] {\n    map j in 0..K { (src[j] + src[j]) * (src[j] * src[j]) + (src[j] + src[j]) }\n}"
        );
        assert_eq!(parse_map(&canonical).unwrap().spec, map.spec);
    }

    #[test]
    fn reject_invalid_shapes_and_map_bodies_with_declaration_spans() {
        for (tail, message) in [
            ("f32[M] { map i in 0..N { x[i] } }", "return shape"),
            ("f32[N, M] { map i in 0..N { x[i] } }", "return shape"),
            ("f16[N] { map i in 0..N { x[i] } }", "return shape"),
            ("f32[N] { map i in 0..K { x[i] } }", "map extent"),
            ("f32[N] { map x in 0..N { x[x] } }", "shadows"),
            ("f32[N] { map i in 0..N { y[i] } }", "unknown capture"),
            ("f32[N] { map i in 0..N { x[i+1] } }", "bounds"),
            ("f32[N] { map i in 0..N { Cpu::new() } }", "calls involving"),
        ] {
            let error = parse_map(&format!("kernel foo(x: f32[N]) ->\n{tail}")).unwrap_err();
            assert_eq!(error.span.line, 2, "{error}");
            assert!(error.message.contains(message), "{error}");
            assert!(error.message.contains("declared at 1:"), "{error}");
        }
    }

    #[test]
    fn reject_excessive_parentheses_and_flat_expression_chains() {
        for expr in ["(".repeat(1024), "x[i]+".repeat(1024)] {
            let src =
                format!("kernel foo(x: f32[N]) -> f32[N] {{ map i in 0..N {{ {expr}x[i] }} }}");
            assert!(parse_map(&src).unwrap_err().message.contains("too complex"));
        }
    }

    const NORMALIZE: &str = "kernel normalize(x: f32[R, C], eps: f32) -> (f32[R, C], f32[R]) {
    reduce_rows r in 0..R, c in 0..C {
        let v = x[r, c];
        let inv = rsqrt(sum(v * v) / f32(C) + eps);
        (v * inv, inv)
    }
}";

    #[test]
    fn typed_outputs_and_collectives_round_trip() -> anyhow::Result<()> {
        let pair = "kernel split_sign(x: f32[N]) -> (f32[N], f32[N]) {
    map i in 0..N {
        let v = x[i];
        (max(v, 0.0), max(-v, 0.0))
    }
}";
        let sum = "kernel totals(x: f32[R, C]) -> f32[R] {
    reduce_rows r in 0..R, c in 0..C {
        sum(x[r, c])
    }
}";
        for source in [NORMALIZE, pair, sum] {
            let checked = parse_map(&source.replace(", ", ","))?;
            assert_eq!(checked.to_string(), source);
            assert_eq!(parse_map(source)?.spec, checked.spec);
            let stores = checked
                .spec
                .stmts
                .iter()
                .filter(|s| matches!(s, ScalarStmt::Store { .. }))
                .count();
            assert_eq!(stores, checked.outputs.len());
        }
        let aliased = NORMALIZE.replace(
            "let inv = rsqrt(sum(v * v) / f32(C) + eps);",
            "let e = eps; let a = sum(v * v) / f32(C) + e; let inv = rsqrt(a);",
        );
        assert_eq!(parse_map(&aliased)?.epsilon(), Some(0));
        let normalize = parse_map(NORMALIZE)?;
        assert_eq!(normalize.outputs, [OutputShape::Full, OutputShape::Rows]);
        assert_eq!(normalize.epsilon(), Some(0));
        assert_eq!(
            parse_map(&NORMALIZE.replace("eps", "small"))?.epsilon(),
            Some(0)
        );
        assert_eq!(
            parse_map(&NORMALIZE.replace(" + eps", " * eps"))?.epsilon(),
            None
        );
        assert!(matches!(
            normalize.spec.stmts.as_slice(),
            [
                ScalarStmt::Let { .. },
                ScalarStmt::Let {
                    expr: ScalarExpr::Reduce { .. },
                    ..
                },
                ScalarStmt::Let { .. },
                ScalarStmt::Store {
                    index: ScalarIndex::Idx2(..),
                    ..
                },
                ScalarStmt::Store {
                    index: ScalarIndex::Idx1(..),
                    ..
                }
            ]
        ));
        Ok(())
    }

    #[test]
    fn row_outputs_require_column_independence() {
        for replacement in ["v", "x[r, c]", "max(inv, v)", "v * 0.0", "clamp(inv, v, v)"] {
            let source = NORMALIZE.replace("inv, inv)", &format!("inv, {replacement})"));
            let err = parse_map(&source).unwrap_err();
            assert!(err.message.contains("column"), "{err}");
            assert_eq!(err.span.line, 5);
        }
        for (from, to) in [
            ("sum(v * v)", "sum(sum(v))"),
            ("f32(C)", "f32(R)"),
            ("x[r, c]", "x[c, r]"),
            ("let v =", "let eps ="),
            ("eps: f32", "c: f32"),
            ("f32[R])", "f32[C])"),
            ("v * inv, inv", "v * inv"),
            ("v * inv, inv", "v * inv, inv, inv"),
            ("reduce_rows", "map"),
        ] {
            let source = NORMALIZE.replace(from, to);
            assert!(parse_map(&source).is_err(), "{source}");
        }
    }

    #[test]
    fn row_bindings_reach_block_ir_with_one_value_per_row() -> anyhow::Result<()> {
        use crate::lang::host::{HostProgram, MatrixRef};
        let x = MatrixRef {
            shape: [2, 3],
            data: &[1., 2., 3., -1., -2., -4.],
        };
        let source = include_str!("../../../../../examples/host/normalize.lam");
        let program = HostProgram::parse(source, "main")?;
        assert_eq!(program.to_string(), source);
        let output = program.compile()?.run_matrix_outputs(&[x], &[0.25], &[])?;
        assert_eq!(output[0].len(), 6);
        assert_eq!(output[1].len(), 2);
        for (row, values) in x.data.as_chunks::<3>().0.iter().enumerate() {
            let inv = (values.iter().map(|v| v * v).sum::<f32>() / 3.0 + 0.25)
                .sqrt()
                .recip();
            assert!((output[1][row] - inv).abs() < 1e-6);
            for (column, value) in values.iter().enumerate() {
                assert!((output[0][3 * row + column] - value * inv).abs() < 1e-6);
            }
        }
        let source = include_str!("../../../../../examples/host/row_sums.lam");
        let program = HostProgram::parse(source, "main")?;
        assert_eq!(program.to_string(), source);
        assert_eq!(program.compile()?.run_matrices(&[x], &[], &[])?, [6., -7.]);
        Ok(())
    }
}
