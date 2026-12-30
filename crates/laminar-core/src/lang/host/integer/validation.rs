//! Sequential checks over host words. The helper returns its input unchanged,
//! so the caller can keep the same allocation and symbolic length.
use super::{
    IntType, IntegerDiagnostic, K, Name, ParseError, Signature, TokenCursor,
    expr::{Expression, Node, Scope},
    fmt, function, unique,
};
use crate::dsl::ScalarBinaryOp as Op;
use std::{collections::BTreeSet, fmt::Write as _};

#[derive(Debug)]
pub(super) struct Validator {
    pub sig: Signature,
    locals: Vec<(String, IntType)>,
    initial: Vec<u32>,
    index: String,
    body: Vec<Step>,
    finish: Vec<Step>,
}

#[derive(Debug)]
enum Step {
    Set(usize, Expression),
    If(Expression, Vec<Step>, Vec<Step>),
    Ensure(Expression, String),
}

impl Validator {
    pub fn starts(cur: &TokenCursor<'_>) -> bool {
        let ident = |offset, name: &str| matches!(&cur.peek_at(offset).kind,K::Ident(s) if s==name);
        ident(1, "for") || (ident(1, "let") && ident(2, "mut") && cur.peek_at(3).kind != K::Eq)
    }

    pub fn parse(cur: &mut TokenCursor<'_>, sig: Signature) -> Result<Self, ParseError> {
        if sig.ty != IntType::U32 || sig.output != sig.ty || sig.dynamic || !sig.scalars.is_empty()
        {
            return Err(ParseError::new(
                sig.name.span,
                "a host check takes and returns one same-shaped u32 vector",
            ));
        }
        let mut names = BTreeSet::from([sig.input.text.clone(), sig.shape.first.0.to_string()]);
        let mut locals = Vec::new();
        let mut initial = Vec::new();
        cur.expect(&K::LBrace)?;
        while cur.at_ident("let") {
            cur.bump();
            cur.expect_keyword("mut")?;
            let local = Name::parse(cur, "mutable word")?;
            unique(&mut names, &local)?;
            cur.expect(&K::Eq)?;
            initial.push(cur.expect_u32("u32 initializer")?);
            if cur.at_ident("u32") {
                cur.bump();
            }
            cur.expect(&K::Semi)?;
            locals.push((local.text, IntType::U32));
        }
        cur.expect_keyword("for")?;
        let index = Name::parse(cur, "loop index")?;
        unique(&mut names, &index)?;
        cur.expect_keyword("in")?;
        cur.expect(&K::Int(0))?;
        cur.expect(&K::Dot)?;
        cur.expect(&K::Dot)?;
        cur.expect_keyword(&sig.input.text)?;
        cur.expect(&K::Dot)?;
        cur.expect_keyword("len")?;
        cur.expect(&K::LParen)?;
        cur.expect(&K::RParen)?;
        let scope = Scope {
            vector: Some((&sig.input.text, &index.text, sig.ty)),
            scalars: &locals,
        };
        let body = block(cur, scope, 0)?;
        let mut finish = Vec::new();
        while cur.at_ident("ensure") {
            finish.push(check(
                cur,
                Scope {
                    vector: None,
                    scalars: &locals,
                },
            )?);
        }
        cur.expect_keyword("Ok")?;
        cur.expect(&K::LParen)?;
        cur.expect_keyword(&sig.input.text)?;
        cur.expect(&K::RParen)?;
        cur.expect(&K::RBrace)?;
        Ok(Self {
            sig,
            locals,
            initial,
            index: index.text,
            body,
            finish,
        })
    }

    pub fn run(
        &self,
        words: &[u32],
        byte_len: Option<u32>,
        offsets: Option<&[u32]>,
    ) -> anyhow::Result<()> {
        let failure =
            |msg: &str, index, value| IntegerDiagnostic::new(msg, index, value, byte_len, offsets);
        let mut locals = self.initial.clone();
        for (index, &word) in words.iter().enumerate() {
            execute(
                &self.body,
                &mut locals,
                Some((index as u32, word)),
                &failure,
            )?;
        }
        execute(&self.finish, &mut locals, None, &failure)
    }

    pub fn write(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.sig.write(f, true)?;
        for ((name, _), value) in self.locals.iter().zip(&self.initial) {
            writeln!(f, "    let mut {name} = {value}u32;")?;
        }
        let input = &self.sig.input.text;
        writeln!(f, "    for {} in 0..{input}.len() {{", self.index)?;
        let scope = Scope {
            vector: Some((input, &self.index, self.sig.ty)),
            scalars: &self.locals,
        };
        write_steps(f, &self.body, scope, 2)?;
        writeln!(f, "    }}")?;
        write_steps(
            f,
            &self.finish,
            Scope {
                vector: None,
                ..scope
            },
            1,
        )?;
        writeln!(f, "    Ok({input})")
    }

    pub fn emit_rust(&self, s: &mut String, slot: usize) -> fmt::Result {
        for (i, v) in self.initial.iter().enumerate() {
            let mutable = if assigned(&self.body, i) { "mut " } else { "" };
            writeln!(s, "    let {mutable}_state{i} = {v}u32;")?;
        }
        writeln!(s, "    for (_i, &_x) in _v{slot}.iter().enumerate() {{")?;
        writeln!(s, "        let _index = _i as u32;")?;
        writeln!(
            s,
            "        let _overflow = || _failure(\"integer overflow\", Some(_index), None);"
        )?;
        emit_steps(s, &self.body, 2, true)?;
        writeln!(s, "    }}")?;
        writeln!(
            s,
            "    let _overflow = || _failure(\"integer overflow after loop\", None, None);"
        )?;
        emit_steps(s, &self.finish, 1, false)
    }
}

fn block(
    cur: &mut TokenCursor<'_>,
    scope: Scope<'_>,
    depth: usize,
) -> Result<Vec<Step>, ParseError> {
    if depth > function::MAX_NESTING {
        return Err(ParseError::new(
            cur.peek().span,
            "host control flow is nested too deeply",
        ));
    }
    cur.expect(&K::LBrace)?;
    let mut steps = Vec::new();
    while !cur.at(&K::RBrace) {
        steps.push(
            if cur.at_ident("ensure") && cur.peek_next().kind == K::LParen {
                check(cur, scope)?
            } else if cur.at_ident("if") && cur.peek_next().kind != K::Eq {
                cur.bump();
                let pred = scope.predicate(cur)?;
                let yes = block(cur, scope, depth + 1)?;
                cur.expect_keyword("else")?;
                Step::If(pred, yes, block(cur, scope, depth + 1)?)
            } else {
                let target = Name::parse(cur, "mutable word, if or ensure")?;
                let slot = scope
                    .scalars
                    .iter()
                    .position(|(n, _)| n == &target.text)
                    .ok_or_else(|| ParseError::new(target.span, "expected a mutable local word"))?;
                cur.expect(&K::Eq)?;
                let expr = scope.value(cur, IntType::U32)?;
                cur.expect(&K::Semi)?;
                Step::Set(slot, expr)
            },
        );
    }
    cur.bump();
    Ok(steps)
}

fn check(cur: &mut TokenCursor<'_>, scope: Scope<'_>) -> Result<Step, ParseError> {
    cur.expect_keyword("ensure")?;
    cur.expect(&K::LParen)?;
    let pred = scope.predicate(cur)?;
    cur.expect(&K::Comma)?;
    let (message, _) = cur.expect_string("failure message")?;
    cur.expect(&K::RParen)?;
    cur.expect(&K::Question)?;
    cur.expect(&K::Semi)?;
    Ok(Step::Ensure(pred, message))
}

fn write_steps(
    f: &mut fmt::Formatter<'_>,
    steps: &[Step],
    scope: Scope<'_>,
    depth: usize,
) -> fmt::Result {
    let indent = "    ".repeat(depth);
    for step in steps {
        write!(f, "{indent}")?;
        match step {
            Step::Set(slot, expr) => {
                write!(f, "{} = ", scope.scalars[*slot].0)?;
                expr.write(f, scope, 0)?;
                writeln!(f, ";")?;
            }
            Step::If(pred, yes, no) => {
                write!(f, "if ")?;
                pred.write(f, scope, 0)?;
                writeln!(f, " {{")?;
                write_steps(f, yes, scope, depth + 1)?;
                writeln!(f, "{indent}}} else {{")?;
                write_steps(f, no, scope, depth + 1)?;
                writeln!(f, "{indent}}}")?;
            }
            Step::Ensure(pred, msg) => {
                write!(f, "ensure(")?;
                pred.write(f, scope, 0)?;
                let escaped = msg
                    .replace('\\', "\\\\")
                    .replace('"', "\\\"")
                    .replace('\n', "\\n")
                    .replace('\r', "\\r")
                    .replace('\t', "\\t")
                    .replace('\0', "\\0");
                writeln!(f, ", \"{escaped}\")?;")?;
            }
        }
    }
    Ok(())
}

fn execute(
    steps: &[Step],
    locals: &mut [u32],
    lane: Option<(u32, u32)>,
    failure: &impl Fn(&str, Option<u32>, Option<i64>) -> IntegerDiagnostic,
) -> anyhow::Result<()> {
    for step in steps {
        let eval = |expr: &Expression| {
            value(expr, locals, lane).ok_or_else(|| match lane {
                Some((i, _)) => failure("integer overflow", Some(i), None),
                None => failure("integer overflow after loop", None, None),
            })
        };
        match step {
            Step::Set(slot, expr) => locals[*slot] = u32::try_from(eval(expr)?)?,
            Step::If(pred, yes, no) => {
                let branch = if eval(pred)? != 0 { yes } else { no };
                execute(branch, locals, lane, failure)?;
            }
            Step::Ensure(pred, msg) if eval(pred)? == 0 => {
                if let Some((i, _)) = lane {
                    return Err(failure(msg, Some(i), None).into());
                }
                let Node::Binary(_, lhs, _) = &pred.node else {
                    unreachable!()
                };
                return Err(failure(msg, None, Some(eval(lhs)?)).into());
            }
            Step::Ensure(..) => {}
        }
    }
    Ok(())
}

// Signed and unsigned words both fit exactly in i64. Reject a wide operation
// that exceeds i64, since its result cannot fit any supported target type.
fn value(expr: &Expression, locals: &[u32], lane: Option<(u32, u32)>) -> Option<i64> {
    let eval = |e: &Expression| value(e, locals, lane);
    let v = match &expr.node {
        Node::Literal(v, _) => *v,
        Node::Index => i64::from(lane?.0),
        Node::Input => i64::from(lane?.1),
        Node::Scalar(i) => i64::from(locals[*i]),
        Node::Cast(_, a) => eval(a)?,
        Node::Select(p, a, b) => {
            let (test, yes, no) = (eval(p)?, eval(a)?, eval(b)?);
            if test != 0 { yes } else { no }
        }
        Node::Binary(op, a, b) => {
            let (a, b) = (eval(a)?, eval(b)?);
            match op {
                Op::Add => a.checked_add(b)?,
                Op::Sub => a.checked_sub(b)?,
                Op::Mul => a.checked_mul(b)?,
                Op::Eq => i64::from(a == b),
                Op::Ne => i64::from(a != b),
                Op::Gt => i64::from(a > b),
                Op::Lt => i64::from(a < b),
                Op::Ge => i64::from(a >= b),
                Op::Le => i64::from(a <= b),
                _ => unreachable!(),
            }
        }
    };
    expr.ty.is_none_or(|ty| ty.contains(v)).then_some(v)
}

fn assigned(steps: &[Step], slot: usize) -> bool {
    steps.iter().any(|step| match step {
        Step::Set(i, _) => *i == slot,
        Step::If(_, yes, no) => assigned(yes, slot) || assigned(no, slot),
        Step::Ensure(..) => false,
    })
}

fn emit_steps(s: &mut String, steps: &[Step], depth: usize, in_loop: bool) -> fmt::Result {
    let indent = "    ".repeat(depth);
    let emit = |e: &Expression| super::rust::rust_expr(e, &|i| format!("_state{i}"));
    for step in steps {
        match step {
            Step::Set(i, e) => writeln!(s, "{indent}_state{i} = {};", emit(e))?,
            Step::If(pred, yes, no) => {
                writeln!(s, "{indent}if {} {{", emit(pred))?;
                emit_steps(s, yes, depth + 1, in_loop)?;
                writeln!(s, "{indent}}} else {{")?;
                emit_steps(s, no, depth + 1, in_loop)?;
                writeln!(s, "{indent}}}")?;
            }
            Step::Ensure(pred, msg) => {
                writeln!(s, "{indent}if !({}) {{", emit(pred))?;
                if in_loop {
                    writeln!(
                        s,
                        "{indent}    return Err(_failure({msg:?}, Some(_index), None));"
                    )?;
                } else {
                    let Node::Binary(_, lhs, _) = &pred.node else {
                        unreachable!()
                    };
                    writeln!(
                        s,
                        "{indent}    return Err(_failure({msg:?}, None, Some(i64::from({}))));",
                        emit(lhs)
                    )?;
                }
                writeln!(s, "{indent}}}")?;
            }
        }
    }
    Ok(())
}
