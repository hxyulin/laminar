//! A small host language whose compiler can also be written in Laminar.
use super::super::{
    ParseError,
    cursor::TokenCursor,
    lexer::{Token, TokenKind as K},
};
use super::Cpu;
use std::{collections::BTreeMap, fmt::Write as _};
mod map;
mod parse;
mod storage;
pub(super) use parse::Layouts;
mod vm;
pub use map::WordMap;
pub use storage::WordStorage;
pub use vm::{Instruction, Limits, Op};

/// A verified operand is either a word or a handle to an entry allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WordType {
    Word,
    Bytes,
    Words,
    MutableWords,
}

/// Facts established by checking the typed operand stack. Operand slots are
/// relative to the current call frame. A result replaces the consumed suffix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WordEffect {
    pub operands: usize,
    pub consumed: usize,
    pub result: Option<WordType>,
    pub locals: usize,
    pub block_start: bool,
}

/// Verified host bytecode. Each record is three u32 words in opcode, argument,
/// source-byte order. Source locations participate in exact stage comparisons.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordProgram(Vec<Instruction>, Vec<WordEffect>);

impl WordProgram {
    /// Read-only instructions paired with their verified frame layouts.
    #[must_use]
    pub fn instructions(&self) -> &[Instruction] {
        &self.0
    }

    /// Per-instruction typed control-flow facts in instruction order.
    #[must_use]
    pub fn effects(&self) -> &[WordEffect] {
        &self.1
    }

    /// Install an independent verifier's frame layouts only after checking
    /// every effect against the ones derived from these instructions.
    pub fn with_checked_effects(self, effects: Vec<WordEffect>) -> Result<Self, String> {
        if effects.len() != self.1.len() {
            return Err(format!(
                "expected {} instruction effects, got {}",
                self.1.len(),
                effects.len()
            ));
        }
        for (pc, (expected, actual)) in self.1.iter().zip(&effects).enumerate() {
            if expected != actual {
                return Err(format!(
                    "effect mismatch at instruction {pc}: expected {expected:?}, got {actual:?}"
                ));
            }
        }
        Ok(Self(self.0, effects))
    }

    /// Check instruction boundaries, slot types, jumps and operand stack heights.
    pub fn decode(words: &[u32]) -> Result<Self, String> {
        let (records, tail) = words.as_chunks::<3>();
        if !tail.is_empty() {
            return Err("partial instruction".into());
        }
        let code = records
            .iter()
            .map(|&[opcode, arg, byte]| {
                Ok(Instruction {
                    op: Op::try_from(opcode)?,
                    arg,
                    byte,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Self::verify(code).map_err(|err| err.message)
    }

    /// Flatten to portable u32 triples.
    #[must_use]
    pub fn words(&self) -> Vec<u32> {
        self.0
            .iter()
            .flat_map(|i| [i.op as u32, i.arg, i.byte])
            .collect()
    }

    /// Execute with a new arena and an explicit resource budget.
    pub fn run_with_limits(&self, src: &[u8], limits: Limits) -> Result<Vec<u32>, String> {
        vm::execute(&self.0, src, limits)
    }

    /// Execute with the standard host limits.
    pub fn run(&self, src: &[u8]) -> Result<Vec<u32>, String> {
        self.run_with_limits(src, Limits::default())
    }

    pub(super) fn rust(&self) -> Result<String, std::fmt::Error> {
        let mut s = String::from(
            "#[allow(dead_code, reason = \"only some worker operations are used by this program\")]\nmod _workers {\n",
        );
        s.push_str(include_str!("../workers.rs"));
        s.push_str(include_str!("../rust_chunks.rs"));
        s.push_str("mod parallel {\n");
        s.push_str(include_str!("../parallel.rs"));
        s.push_str("}\n}\nuse _workers::Cpu;\nmod _vm {\n");
        s.push_str(include_str!("vm.rs"));
        writeln!(
            s,
            "}}\npub fn run(input: &[u8]) -> Result<Vec<u32>, String> {{"
        )?;
        writeln!(
            s,
            "    use _vm::{{Instruction, Op}};\n    const CODE: &[Instruction] = &["
        )?;
        for i in &self.0 {
            writeln!(
                s,
                "        Instruction {{ op: Op::{:?}, arg: {}, byte: {} }},",
                i.op, i.arg, i.byte
            )?;
        }
        writeln!(
            s,
            "    ];\n    _vm::execute(CODE, input, _vm::Limits::default())\n}}"
        )?;
        Ok(s)
    }

    fn verify(code: Vec<Instruction>) -> Result<Self, VerificationError> {
        let mut effects = vec![WordEffect::default(); code.len()];
        let mut begin = 0;
        for (pc, ins) in code.iter().enumerate() {
            if ins.op == Op::Function {
                verify_body(&code, begin, pc, &mut effects)?;
                begin = pc + 1;
            }
        }
        verify_body(&code, begin, code.len(), &mut effects)?;
        Ok(Self(code, effects))
    }
}

// Keep the offending instruction's byte through verification so a frontend
// with the original tokens can recover its line and Unicode column.
struct VerificationError {
    byte: Option<u32>,
    message: String,
}

impl Instruction {
    fn invalid(self, message: &str) -> VerificationError {
        VerificationError {
            byte: Some(self.byte),
            message: self.error(message),
        }
    }
}

// A signature stores only its non-word parameter positions. No allocation is
// proportional to the untrusted arity field in a saved compiler snapshot.
fn reference_params(body: &[Instruction]) -> &[Instruction] {
    let n = body
        .iter()
        .take_while(|i| matches!(i.op, Op::BytesParam | Op::WordsParam | Op::VecParam))
        .count();
    &body[..n]
}

fn parameter(refs: &[Instruction], slot: u32) -> Option<Op> {
    refs.binary_search_by_key(&slot, |i| i.arg)
        .ok()
        .map(|i| refs[i].op)
}

enum Loan {
    Exclusive,
    Shared(usize),
}

// Only a call can consume a reference. Keep each borrow live through the
// evaluation of the remaining arguments, including nested calls.
#[derive(Default)]
struct Operands {
    values: Vec<Option<(u32, Op)>>,
    live: BTreeMap<u32, Loan>,
}

impl Operands {
    fn borrow(&mut self, ins: Instruction, kind: Op) -> Result<(), VerificationError> {
        match (self.live.get_mut(&ins.arg), kind) {
            (None, _) => {
                let loan = if kind == Op::VecParam {
                    Loan::Exclusive
                } else {
                    Loan::Shared(1)
                };
                self.live.insert(ins.arg, loan);
            }
            (Some(Loan::Shared(count)), Op::WordsParam | Op::BytesParam) => *count += 1,
            _ => return Err(ins.invalid("conflicting vector borrows")),
        }
        self.values.push(Some((ins.arg, kind)));
        Ok(())
    }

    fn call(&mut self, ins: Instruction, code: &[Instruction]) -> Result<(), VerificationError> {
        let pc = ins.arg as usize;
        let target = code
            .get(pc)
            .filter(|t| t.op == Op::Function)
            .ok_or_else(|| ins.invalid("invalid call target"))?;
        let base = self
            .values
            .len()
            .checked_sub(target.arg as usize)
            .ok_or_else(|| ins.invalid("stack underflow"))?;
        let mut refs = reference_params(&code[pc + 1..]).iter().peekable();
        for (i, arg) in self.values.drain(base..).enumerate() {
            let expected = refs.next_if(|r| r.arg as usize == i).map(|r| r.op);
            if arg.map(|(_, kind)| kind) != expected {
                return Err(ins.invalid("call argument type mismatch"));
            }
            if let Some((slot, _)) = arg {
                match self.live.get_mut(&slot) {
                    Some(Loan::Shared(n)) if *n > 1 => *n -= 1,
                    _ => {
                        self.live.remove(&slot);
                    }
                }
            }
        }
        self.values.push(None);
        Ok(())
    }

    fn words(
        &mut self,
        ins: Instruction,
        pop: usize,
        push: usize,
    ) -> Result<(), VerificationError> {
        if matches!(
            ins.op,
            Op::Index | Op::Length | Op::RefIndex | Op::RefLength
        ) && matches!(self.live.get(&ins.arg), Some(Loan::Exclusive))
        {
            return Err(ins.invalid("read of mutably borrowed vector"));
        }
        // A pop can appear in a later argument while a borrow is pending.
        if matches!(
            ins.op,
            Op::Pop | Op::RefPop | Op::Truncate | Op::RefTruncate
        ) && self.live.contains_key(&ins.arg)
        {
            return Err(ins.invalid("write to borrowed vector"));
        }
        let base = self
            .values
            .len()
            .checked_sub(pop)
            .ok_or_else(|| ins.invalid("stack underflow"))?;
        if self.values[base..].iter().any(Option::is_some) {
            return Err(ins.invalid("expected a word, found a reference"));
        }
        if push == 0 && base != 0 {
            return Err(ins.invalid("nonempty stack after statement"));
        }
        self.values.truncate(base);
        self.values.resize(base + push, None);
        Ok(())
    }
}

fn borrow_kind(
    ins: Instruction,
    entry: bool,
    prefix: &[Instruction],
) -> Result<Op, VerificationError> {
    let slot = ins.arg as usize;
    let kind = match ins.op {
        Op::Borrow | Op::BorrowMut if entry => {
            if slot == 0 {
                Op::BytesParam
            } else if prefix.get(slot - 1).is_some_and(|s| s.op == Op::Vector) {
                Op::VecParam
            } else {
                return Err(ins.invalid("expected a vector slot"));
            }
        }
        Op::Reborrow | Op::ReborrowMut if !entry => parameter(prefix, ins.arg)
            .ok_or_else(|| ins.invalid("expected a reference parameter"))?,
        _ => return Err(ins.invalid("invalid borrow source")),
    };
    match (ins.op, kind) {
        (Op::BorrowMut | Op::ReborrowMut, Op::VecParam) => Ok(Op::VecParam),
        (Op::BorrowMut | Op::ReborrowMut, _) => {
            Err(ins.invalid("cannot mutably borrow a read-only slice"))
        }
        (_, Op::VecParam) => Ok(Op::WordsParam),
        _ => Ok(kind),
    }
}

fn signature(
    body: &[Instruction],
    header: Option<u32>,
) -> Result<(usize, usize, &[Instruction]), VerificationError> {
    let Some(header) = header else {
        let prefix = body
            .iter()
            .take_while(|i| matches!(i.op, Op::Scalar | Op::Vector | Op::Records | Op::Cpu))
            .count();
        return Ok((0, prefix, &[]));
    };
    let params = header as usize;
    let refs = reference_params(body);
    for (i, r) in refs.iter().enumerate() {
        if r.arg as usize >= params || i > 0 && r.arg <= refs[i - 1].arg {
            return Err(r.invalid("invalid reference parameter position"));
        }
    }
    Ok((params, refs.len(), refs))
}

// Each body has its own operand stack and lexical locals. Every branch must
// land on a statement boundary with the same active bindings. This also
// verifies code after early returns without needing to simulate calls.
fn verify_body(
    code: &[Instruction],
    begin: usize,
    end: usize,
    effects: &mut [WordEffect],
) -> Result<(), VerificationError> {
    let entry = begin == 0;
    let body = &code[begin..end];
    let terminal = if entry { Op::Return } else { Op::Ret };
    if body.last().is_none_or(|ins| ins.op != terminal) {
        return Err(VerificationError {
            byte: None,
            message: "missing final return".into(),
        });
    }
    let (params, prefix, refs) = signature(body, code[..begin].last().map(|i| i.arg))?;
    effects[begin].block_start = true;
    // The last active Bind PC identifies the whole lexical prefix. Unlike a
    // depth alone, it distinguishes sibling blocks that reuse the same slots.
    let mut bindings = Vec::new();
    let mut operands = Operands::default();
    let mut heights = Vec::with_capacity(body.len());
    for (i, &ins) in body.iter().enumerate() {
        heights.push((operands.values.len(), bindings.last().copied()));
        let locals = params
            .checked_add(bindings.len())
            .ok_or_else(|| ins.invalid("too many locals"))?;
        let slot = ins.arg as usize;
        let pc = begin + i;
        if matches!(ins.op, Op::Call | Op::Branch | Op::Jump | Op::Ret) && pc + 1 < end {
            effects[pc + 1].block_start = true;
        }
        let effect = &mut effects[pc];
        effect.operands = operands.values.len();
        effect.locals = locals;
        let (pop, push) = match ins.op {
            Op::Call => {
                operands.call(ins, code)?;
                effect.consumed = code[slot].arg as usize;
                effect.result = Some(WordType::Word);
                continue;
            }
            Op::BytesParam | Op::WordsParam | Op::VecParam if i < refs.len() => continue,
            Op::Borrow | Op::BorrowMut | Op::Reborrow | Op::ReborrowMut => {
                let kind = borrow_kind(ins, entry, &body[..prefix])?;
                operands.borrow(ins, kind)?;
                effect.result = Some(match kind {
                    Op::BytesParam => WordType::Bytes,
                    Op::WordsParam => WordType::Words,
                    Op::VecParam => WordType::MutableWords,
                    _ => unreachable!("verified borrow kind"),
                });
                continue;
            }
            op if op.uses_reference() => reference_effect(ins, refs)?,
            Op::Ret if !entry && slot == 0 => (1, 0),
            Op::Ret => return Err(ins.invalid("invalid word return")),
            Op::Bind => {
                if slot != locals {
                    return Err(ins.invalid("invalid binding slot"));
                }
                bindings.push(i);
                (1, 0)
            }
            Op::Leave => {
                if slot > bindings.len() {
                    return Err(ins.invalid("invalid scope exit"));
                }
                bindings.truncate(bindings.len() - slot);
                (0, 0)
            }
            Op::Get | Op::Set if slot >= locals || parameter(refs, ins.arg).is_some() => {
                return Err(ins.invalid("invalid word slot"));
            }
            Op::Get | Op::Constant => (0, 1),
            Op::Drop if slot == 0 => (1, 0),
            Op::Set | Op::Check => (1, 0),
            Op::CheckAt => (2, 0),
            Op::Jump | Op::Branch => {
                if !(begin + prefix..end).contains(&slot) {
                    return Err(ins.invalid("invalid jump target"));
                }
                (usize::from(ins.op == Op::Branch), 0)
            }
            Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Div
            | Op::Rem
            | Op::Eq
            | Op::Ne
            | Op::Lt
            | Op::Le
            | Op::Gt
            | Op::Ge
                if slot == 0 =>
            {
                (2, 1)
            }
            _ if entry => entry_effect(body, prefix, i, ins)?,
            _ => return Err(ins.invalid("invalid helper instruction")),
        };
        operands.words(ins, pop, push)?;
        effect.consumed = pop;
        effect.result = (push != 0).then_some(WordType::Word);
    }
    verify_edges(body, begin, &heights, effects)
}

fn verify_edges(
    body: &[Instruction],
    begin: usize,
    heights: &[(usize, Option<usize>)],
    effects: &mut [WordEffect],
) -> Result<(), VerificationError> {
    for (i, ins) in body.iter().enumerate() {
        if matches!(ins.op, Op::Jump | Op::Branch) {
            if heights[ins.arg as usize - begin] != (0, heights[i].1) {
                return Err(ins.invalid("jump into expression or across local scopes"));
            }
            effects[ins.arg as usize].block_start = true;
        }
    }
    Ok(())
}

fn reference_effect(
    ins: Instruction,
    refs: &[Instruction],
) -> Result<(usize, usize), VerificationError> {
    let mode =
        parameter(refs, ins.arg).ok_or_else(|| ins.invalid("expected a reference parameter"))?;
    match ins.op {
        Op::RefLength => Ok((0, 1)),
        Op::RefIndex => Ok((1, 1)),
        Op::RefPush | Op::RefTruncate if mode == Op::VecParam => Ok((1, 0)),
        Op::RefPop if mode == Op::VecParam => Ok((0, 1)),
        Op::RefWrite if mode == Op::VecParam => Ok((2, 0)),
        _ => Err(ins.invalid("cannot write a read-only slice")),
    }
}

// Only the entry owns data slots, a source slice and an optional CPU.
fn entry_effect(
    body: &[Instruction],
    prefix: usize,
    pc: usize,
    ins: Instruction,
) -> Result<(usize, usize), VerificationError> {
    let slot = ins.arg as usize;
    let is_slot = |kind| slot > 0 && slot <= prefix && body[slot - 1].op == kind;
    match ins.op {
        Op::Scalar | Op::Vector | Op::Records | Op::Cpu if pc >= prefix => {
            Err(ins.invalid("declaration after code"))
        }
        Op::Cpu if pc + 1 != prefix || slot != 0 => {
            Err(ins.invalid("expected CPU after data declarations"))
        }
        Op::Records if slot == 0 => Err(ins.invalid("invalid record width")),
        Op::Vector if slot != 0 => Err(ins.invalid("unexpected vector argument")),
        Op::Scalar | Op::Vector | Op::Records | Op::Cpu => Ok((0, 0)),
        op if op.arity() != 0 => {
            if prefix == 0
                || body[prefix - 1].op != Op::Cpu
                || !is_slot(Op::Vector)
                || pc < op.arity()
            {
                return Err(ins.invalid("invalid CPU call"));
            }
            for (i, arg) in body[pc - op.arity()..pc].iter().enumerate() {
                let id = arg.arg as usize;
                if arg.op != Op::Constant
                    || (i == 0 || op != Op::Histogram)
                        && (id == 0 || id > prefix || body[id - 1].op != Op::Vector)
                {
                    return Err(ins.invalid("invalid CPU argument"));
                }
            }
            Ok((op.arity(), 0))
        }
        Op::Store | Op::Load if !is_slot(Op::Scalar) => Err(ins.invalid("expected scalar")),
        Op::Index | Op::Length if slot != 0 && !is_slot(Op::Vector) && !is_slot(Op::Records) => {
            Err(ins.invalid("expected vector"))
        }
        Op::Write | Op::Pop if !is_slot(Op::Vector) => {
            Err(ins.invalid("expected mutable word vector"))
        }
        Op::Push | Op::Return | Op::Truncate if !is_slot(Op::Vector) && !is_slot(Op::Records) => {
            Err(ins.invalid("expected owned vector"))
        }
        Op::Return if pc + 1 != body.len() => Err(ins.invalid("premature return")),
        Op::Return => Ok((0, 0)),
        Op::Load | Op::Length | Op::Pop => Ok((0, 1)),
        Op::Index => Ok((1, 1)),
        Op::Push if is_slot(Op::Records) => Ok((body[slot - 1].arg as usize, 0)),
        Op::Store | Op::Push | Op::Truncate => Ok((1, 0)),
        Op::Write => Ok((2, 0)),
        _ => Err(ins.invalid("invalid entry instruction")),
    }
}

#[derive(Debug)]
pub(super) struct Program {
    pub code: WordProgram,
    pub formatted: String,
}

impl WordProgram {
    /// Instruction count, including declarations.
    #[must_use]
    pub fn instruction_count(&self) -> usize {
        self.0.len()
    }

    /// Run this compiler on a source file and verify the resulting host code.
    pub fn compile_host(&self, source: &[u8]) -> Result<Self, String> {
        Self::decode_host(&self.run(source)?, source.len())
    }

    /// Verify a compiler result and check positions against the original input.
    pub fn decode_host(words: &[u32], source_len: usize) -> Result<Self, String> {
        let program = Self::decode(words)?;
        if let Some(ins) = program.0.iter().find(|i| i.byte as usize >= source_len) {
            return Err(ins.error("host location out of range"));
        }
        Ok(program)
    }

    /// Run this compiler on a map expression, then verify its postfix program.
    pub fn compile_map(&self, source: &[u8]) -> Result<WordMap, String> {
        WordMap::decode(&self.run(source)?, source.len())
    }
}
