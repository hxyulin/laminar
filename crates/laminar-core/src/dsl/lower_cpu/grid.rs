//! Lower a block's explicit grid once per call, before entering the CTA loops.
//! The C ABI returns void. Invalid dynamic extents therefore launch no blocks.

use std::{collections::BTreeMap, fmt::Write as _};

use anyhow::{Context as _, Result, bail, ensure};

use crate::{
    dsl::{BlockKernel, KernelAbi, QuantEncoding as Q, emit_block_cpu::cpp_safe_ident},
    lang::DimExpr as D,
};

pub(super) fn expressions(kernel: &mut BlockKernel) -> Result<[String; 3]> {
    let mut result = kernel.launch.default_grid.map(|n| format!("{}u", n.max(1)));
    let Some(grid) = kernel.grid_exprs.as_deref() else {
        return Ok(result);
    };
    for (axis, expr) in grid.iter().enumerate() {
        let mut names = Vec::new();
        expr.collect_syms(&mut names);
        if names.is_empty() {
            let extent = u32::try_from(expr.eval(&BTreeMap::new())?)
                .with_context(|| format!("CPU grid axis {axis} exceeds u32"))?;
            kernel.launch.default_grid[axis] = extent;
            result[axis] = format!("{extent}u");
        } else {
            let mut prefix = String::from("_grid_dim");
            while names.iter().any(|name| name.starts_with(&prefix)) {
                prefix.push('_');
            }
            let mut code = GridCode {
                abi: &kernel.abi,
                prefix,
                next: 0,
                body: String::from("[&]() -> uint32_t {\n"),
            };
            let value = code.emit(expr)?;
            let _ = write!(
                code.body,
                "    return {value} <= UINT32_MAX ? static_cast<uint32_t>({value}) : 0u;\n}}()"
            );
            result[axis] = code.body;
        }
    }
    Ok(result)
}

struct GridCode<'a> {
    abi: &'a KernelAbi,
    prefix: String,
    next: usize,
    body: String,
}

impl GridCode<'_> {
    // Give each operand a name so nested ceiling divisions grow linearly.
    fn emit(&mut self, expr: &D) -> Result<String> {
        let rhs = match expr {
            D::Const(n) => format!("{n}ull"),
            D::Sym(name) => {
                let Some(s) = self.abi.scalars().find(|s| s.name == *name) else {
                    bail!("CPU grid dimension `{name}` is not a scalar parameter");
                };
                let id = cpp_safe_ident(name);
                match s.encoding {
                    Q::I32 | Q::I64 | Q::Int8 => {
                        let _ = writeln!(self.body, "    if ({id} < 0) return 0u;");
                    }
                    Q::U8 | Q::U16 | Q::U32 | Q::U64 => {}
                    _ => bail!("CPU grid dimension `{name}` requires an integer parameter"),
                }
                format!("static_cast<uint64_t>({id})")
            }
            D::Add(a, b) => {
                let (a, b) = (self.emit(a)?, self.emit(b)?);
                format!("({a} > UINT64_MAX - {b}) ? UINT64_MAX : {a} + {b}")
            }
            D::Sub(a, b) => {
                let (a, b) = (self.emit(a)?, self.emit(b)?);
                let _ = writeln!(self.body, "    if ({a} < {b}) return 0u;");
                format!("{a} - {b}")
            }
            D::Mul(a, b) => {
                let (a, b) = (self.emit(a)?, self.emit(b)?);
                format!("({b} && {a} > UINT64_MAX / ({b} ? {b} : 1u)) ? UINT64_MAX : {a} * {b}")
            }
            D::Div(a, b) | D::CeilDiv(a, b) => {
                ensure!(**b != D::Const(0), "division by zero in CPU grid `{expr}`");
                let (a, b) = (self.emit(a)?, self.emit(b)?);
                let _ = writeln!(self.body, "    if ({b} == 0) return 0u;");
                if matches!(expr, D::Div(..)) {
                    let _ = writeln!(self.body, "    if ({a} % {b}) return 0u;");
                    format!("{a} / {b}")
                } else {
                    format!("{a} / {b} + ({a} % {b} != 0)")
                }
            }
        };
        let tmp = format!("{}{}", self.prefix, self.next);
        self.next += 1;
        let _ = writeln!(self.body, "    const uint64_t {tmp} = {rhs};");
        Ok(tmp)
    }
}
