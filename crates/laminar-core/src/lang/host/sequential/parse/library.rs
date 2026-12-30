//! Calls to an explicitly constructed CPU. Vector operands are immutable
//! until the call completes and the destination can alias either argument.
use super::{K, Kind, Op, Parser, Result};
use std::fmt::Write as _;

impl Parser<'_, '_> {
    pub(super) fn cpu(&mut self) -> Result<()> {
        if self.cpu.is_some() {
            return Err(self.error("only one CPU per sequential entry"));
        }
        let byte = self.byte();
        let (name, span) = self.cur.expect_ident("CPU name")?;
        self.check_name(&name, span)?;
        self.cur.expect(&K::Eq)?;
        self.cur.expect_keyword("Cpu")?;
        self.cur.bump_colon_colon()?;
        self.cur.expect_keyword("new")?;
        self.cur.expect(&K::LParen)?;
        self.cur.expect(&K::RParen)?;
        self.cur.expect(&K::Question)?;
        self.cur.expect(&K::Semi)?;
        self.line(&format!("let {name} = Cpu::new()?;"));
        self.cpu = Some(name);
        self.emit(Op::Cpu, 0, byte);
        Ok(())
    }

    fn borrow_words(&mut self) -> Result<()> {
        self.cur.expect(&K::Amp)?;
        let pos = self.byte();
        let (name, slot, kind) = self.symbol()?;
        if kind != Kind::Vector {
            return Err(self.error("expected a word vector"));
        }
        write!(self.text, "&{name}").unwrap();
        self.emit(Op::Constant, slot, pos);
        Ok(())
    }

    pub(super) fn library(&mut self, dst: u32) -> Result<()> {
        self.cur.expect(&K::Eq)?;
        let cpu = self
            .cpu
            .as_ref()
            .filter(|name| !self.locals.iter().any(|(local, _)| local == *name))
            .ok_or_else(|| self.error("expected an explicit CPU"))?;
        self.cur.expect_keyword(cpu)?;
        self.cur.expect(&K::Dot)?;
        let byte = self.byte();
        let (name, site) = self.cur.expect_ident("CPU operation")?;
        let op = match name.as_str() {
            "radix_sort" => Op::Sort,
            "unique" => Op::Unique,
            "histogram" => Op::Histogram,
            "scatter" => Op::Scatter,
            "segmented_inclusive_scan" => Op::Inclusive,
            "segmented_exclusive_scan" => Op::Exclusive,
            _ => return Err(super::ParseError::new(site, "unknown CPU word operation")),
        };
        self.cur.expect(&K::LParen)?;
        write!(self.text, " = {cpu}.{name}(").unwrap();
        self.borrow_words()?;
        if op.arity() == 2 {
            self.cur.expect(&K::Comma)?;
            self.text.push_str(", ");
            if op == Op::Histogram {
                let pos = self.byte();
                let bins = self.cur.expect_u32("histogram bins")?;
                write!(self.text, "{bins}").unwrap();
                self.emit(Op::Constant, bins, pos);
            } else {
                self.borrow_words()?;
            }
        }
        self.cur.expect(&K::RParen)?;
        self.cur.expect(&K::Question)?;
        self.text.push_str(")?");
        self.emit(op, dst, byte);
        Ok(())
    }
}
