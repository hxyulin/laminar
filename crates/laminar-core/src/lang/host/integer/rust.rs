//! Independent checked Rust lowering for CPU-only integer programs.
use super::{
    Device, IntType, IntegerPrimitive, IntegerProgram, IntegerStage,
    expr::{Expression, Node, comparison},
};
use crate::dsl::ScalarBinaryOp as Op;
use std::fmt::Write as _;

impl IntegerProgram {
    fn rust_prelude(&self) -> String {
        let mut s = String::new();
        if self.stages.iter().any(|stage| stage.primitive().is_some()) {
            s.push_str("#[allow(dead_code, reason = \"each entry uses only part of the CPU API\")]\nmod _scan {\n");
            s.push_str(include_str!("../workers.rs"));
            s.push_str(include_str!("../rust_chunks.rs"));
            s.push_str(include_str!("scan.rs"));
            s.push_str("}\n");
        }
        if self.validator.is_some() {
            s.push_str("#[allow(dead_code, reason = \"offsets are only needed after compaction\")]\nmod _diagnostic {\n");
            s.push_str(include_str!("diagnostic.rs"));
            s.push_str("}\n");
        }
        s
    }

    pub(in crate::lang::host) fn emit_rust(&self) -> anyhow::Result<String> {
        if let Some(program) = &self.sequential {
            return Ok(program.code.rust()?);
        }
        anyhow::ensure!(
            self.stages
                .iter()
                .all(|stage| stage.device() == Device::Cpu),
            "standalone CPU Rust does not support GPU placement"
        );
        let mut s = self.rust_prelude();
        write!(s, "pub fn run(input: &[{}]", self.input)?;
        for (i, (_, ty)) in self.scalars.iter().enumerate() {
            write!(s, ", _arg{i}: {ty}")?;
        }
        writeln!(s, ") -> Result<Vec<{}>, String> {{", self.result.ty)?;
        s.push_str(
            "    let _ = u32::try_from(input.len()).map_err(|_| \"map length exceeds u32\")?;\n",
        );
        if self.validator.is_some() {
            let mutable = if self.stages.iter().any(|stage| stage.record_offsets) {
                "mut "
            } else {
                ""
            };
            writeln!(s, "    let {mutable}_offsets: Option<Vec<u32>> = None;")?;
        }
        writeln!(s, "    let _v0 = input;")?;
        for (i, stage) in self.stages.iter().enumerate() {
            let src = stage.input.slot;
            write!(s, "    let _v{} = ", i + 1)?;
            match stage.primitive() {
                Some(IntegerPrimitive::Compact) => {
                    writeln!(
                        s,
                        "_scan::compact(&_v{src}[..], &_v{}[..])?;",
                        stage.mask.unwrap()
                    )?;
                }
                Some(p) => {
                    writeln!(
                        s,
                        "_scan::prefix(&_v{src}[..], {})?;",
                        p == IntegerPrimitive::InclusiveScan
                    )?;
                }
                None => stage.emit_rust_map(&mut s, src)?,
            }
            if stage.record_offsets {
                writeln!(
                    s,
                    "    _diagnostic::compact_offsets(&mut _offsets, &_v{}[..], _v{}.len())?;",
                    stage.mask.unwrap(),
                    i + 1
                )?;
            }
            if self.last_use[i + 1] <= i {
                writeln!(s, "    drop(_v{});", i + 1)?;
            }
            for slot in [Some(src), stage.mask.filter(|&m| m != src)]
                .into_iter()
                .flatten()
            {
                if slot != 0 && self.last_use[slot] == i {
                    writeln!(s, "    drop(_v{slot});")?;
                }
            }
        }
        let slot = self.result.slot;
        if let Some(check) = &self.validator {
            let len = if self.input == IntType::U8 {
                "Some(input.len() as u32)"
            } else {
                "None"
            };
            writeln!(
                s,
                "    let _failure = |msg: &str, i, value| _diagnostic::IntegerDiagnostic::new(msg, i, value, {len}, _offsets.as_deref()).to_string();"
            )?;
            check.emit_rust(&mut s, slot)?;
        }
        let owned = if slot == 0 { ".to_vec()" } else { "" };
        writeln!(s, "    Ok(_v{slot}{owned})\n}}")?;
        Ok(s)
    }
}

impl IntegerStage {
    fn emit_rust_map(&self, s: &mut String, src: usize) -> anyhow::Result<()> {
        let map = self.map()?;

        let expr = rust_expr(&map.expr, &|i| format!("_arg{}", self.args[i]));
        writeln!(s, "_v{src}.iter().enumerate().map(|(_i, &_x)| {{")?;
        writeln!(
            s,
            "        let _overflow = || format!(\"integer overflow at element {{_i}}\");"
        )?;
        writeln!(s, "        let _index = _i as u32;")?;
        if let Some(iter) = &map.iteration {
            let n = self.args.len();
            let update = rust_expr(&iter.update, &|i| match i {
                _ if i == n => "_acc".into(),
                _ if i == n + 1 => "_step".into(),
                _ => format!("_arg{}", self.args[i]),
            });
            writeln!(s, "        let mut _acc = {expr};")?;
            writeln!(s, "        for _step in 0..{}u32 {{", iter.count)?;
            writeln!(s, "            _acc = {update};")?;
            writeln!(s, "        }}")?;
            writeln!(s, "        Ok(_acc)")?;
        } else {
            writeln!(s, "        Ok({expr})")?;
        }
        writeln!(
            s,
            "    }}).collect::<Result<Vec<{}>, String>>()?;",
            self.output_type()
        )?;
        Ok(())
    }
}

pub(super) fn rust_expr(e: &Expression, scalar: &impl Fn(usize) -> String) -> String {
    let emit = |a: &Expression| rust_expr(a, scalar);
    match &e.node {
        Node::Input => "_x".into(),
        Node::Index => "_index".into(),
        Node::Scalar(i) => scalar(*i),
        Node::Literal(v, _) => format!("{v}{}", e.ty.unwrap()),
        Node::Cast(ty, arg) => {
            format!("{ty}::try_from({}).map_err(|_| _overflow())?", emit(arg))
        }
        Node::Select(p, a, b) => format!(
            "{{ let (p, a, b) = ({}, {}, {}); if p {{ a }} else {{ b }} }}",
            emit(p),
            emit(a),
            emit(b)
        ),
        Node::Binary(op, a, b) if comparison(*op) => {
            format!("{} {} {}", emit(a), op.infix_token().unwrap(), emit(b))
        }
        Node::Binary(op, a, b) => {
            let method = match op {
                Op::Add => "checked_add",
                Op::Sub => "checked_sub",
                Op::Mul => "checked_mul",
                _ => unreachable!(),
            };
            format!("({}).{method}({}).ok_or_else(_overflow)?", emit(a), emit(b))
        }
    }
}
