//! Each verified basic block is a C-ABI function. Guaranteed tail transfers
//! keep guest recursion off the machine stack. Calls save a code continuation
//! and a result address in two private frame words before copying parameters.
//! The remaining frame holds entry scalars, locals and the operand suffix.
//! A Bind promotes the top operand into the next local without a move.
use std::fmt::{Arguments, Write as _};

use anyhow::ensure;
use laminar_core::lang::host::{WordEffect, WordInstruction, WordOp as Op, WordProgram};

use super::{DEPTH, FAILURE, FUEL, MAX_DEPTH, OVERFLOW, ZERO};

const HEADER: usize = 2;
const ABI: &str = "(ptr, ptr, i64, i64, ptr) -> i64 cc(c)";

pub(super) fn emit(program: &WordProgram) -> anyhow::Result<(String, usize)> {
    let code = program.instructions();
    let effects = program.effects();
    ensure!(
        u32::try_from(code.len()).is_ok(),
        "native program exceeds u32"
    );
    let locals = HEADER
        + code
            .iter()
            .take_while(|i| matches!(i.op, Op::Scalar | Op::Vector | Op::Records))
            .count();
    // The arity of an unused function is untrusted and can be u32::MAX.
    // Only calls with a verified argument suffix can make a body reachable.
    let mut live = vec![false; code.len()];
    let mut pending = vec![0];
    while let Some(start) = pending.pop() {
        if live[start] {
            continue;
        }
        for (pc, ins) in code.iter().enumerate().skip(start) {
            if ins.op == Op::Function {
                break;
            }
            live[pc] = true;
            if ins.op == Op::Call {
                pending.push(ins.arg as usize + 1);
            }
        }
    }
    let frame = locals
        + effects
            .iter()
            .zip(&live)
            .filter(|(_, used)| **used)
            .map(|(e, _)| e.locals + e.operands)
            .max()
            .unwrap_or(0)
        + 1;
    let mut text = String::new();
    let mut pc = 0;
    while pc < code.len() {
        if !live[pc] {
            pc += 1;
            continue;
        }
        // Bound codegen work per region even for long straight-line programs.
        let mut end = pc + 1;
        while end < code.len()
            && end - pc < 64
            && !effects[end].block_start
            && code[end].op != Op::Function
        {
            end += 1;
        }
        writeln!(
            text,
            "func @lam_word_{pc}{ABI} {{\nb0(v0: ptr, v1: ptr, v2: i64, v3: i64, v4: ptr):"
        )
        .unwrap();
        let mut block = Block {
            text: &mut text,
            next: 5,
            label: 0,
            start: pc,
            locals,
            frame,
        };
        for index in pc..end {
            let ins = code[index];
            let effect = effects[index];
            let last = index + 1 == end;
            // A failed step must precede any trap or externally visible
            // operation. Other instructions can share the next budget guard.
            if last || !infallible(ins.op) {
                block.budget(index);
            }
            if last {
                let cost = block.constant((end - pc) as u64);
                let fuel = block.value(format_args!("isub v3, v{cost}"));
                if !block.exit(index, ins, effect, fuel) {
                    block.instruction(index, ins, effect);
                    block.jump(end, fuel);
                }
            } else {
                block.instruction(index, ins, effect);
            }
        }
        text.push_str("}\n\n");
        pc = end;
    }
    Ok((text, frame))
}

fn infallible(op: Op) -> bool {
    matches!(
        op,
        Op::Scalar
            | Op::Vector
            | Op::Records
            | Op::BytesParam
            | Op::WordsParam
            | Op::VecParam
            | Op::Constant
            | Op::Borrow
            | Op::BorrowMut
            | Op::Reborrow
            | Op::ReborrowMut
            | Op::Get
            | Op::Set
            | Op::Load
            | Op::Store
            | Op::Bind
            | Op::Leave
            | Op::Drop
            | Op::Eq
            | Op::Ne
            | Op::Lt
            | Op::Le
            | Op::Gt
            | Op::Ge
    )
}

struct Block<'a> {
    text: &'a mut String,
    next: usize,
    label: usize,
    start: usize,
    locals: usize,
    frame: usize,
}

impl Block<'_> {
    fn value(&mut self, rhs: Arguments<'_>) -> usize {
        let v = self.next;
        self.next += 1;
        writeln!(self.text, "    v{v} = {rhs}").unwrap();
        v
    }

    fn constant(&mut self, n: u64) -> usize {
        self.value(format_args!("iconst.i64 {}", n.cast_signed()))
    }

    fn address(&mut self, slot: usize) -> usize {
        let bytes = self.constant((slot * 8) as u64);
        self.value(format_args!("ptradd v1, v{bytes}"))
    }

    fn read(&mut self, slot: usize) -> usize {
        let addr = self.address(slot);
        self.value(format_args!("load.i64 v{addr}"))
    }

    fn store(&mut self, slot: usize, v: usize) {
        let addr = self.address(slot);
        writeln!(self.text, "    store v{v}, v{addr}").unwrap();
    }

    fn guard(&mut self, valid: usize, error: usize) {
        let ok = self.label + 1;
        let bad = self.label + 2;
        self.label = bad;
        writeln!(
            self.text,
            "    brif v{valid}, b{ok}, b{bad}\nb{bad}:\n    return v{error}\nb{ok}:"
        )
        .unwrap();
    }

    fn budget(&mut self, pc: usize) {
        let offset = self.constant((pc - self.start) as u64);
        let valid = self.value(format_args!("icmp.ugt v3, v{offset}"));
        let base = self.constant(FUEL + self.start as u64);
        let exhausted = self.value(format_args!("iadd v3, v{base}"));
        self.guard(valid, exhausted);
    }

    fn jump(&mut self, pc: usize, fuel: usize) {
        writeln!(
            self.text,
            "    return_call @lam_word_{pc}(v0, v1, v2, v{fuel}, v4)"
        )
        .unwrap();
    }

    fn exit(&mut self, pc: usize, ins: WordInstruction, effect: WordEffect, fuel: usize) -> bool {
        let base = self.locals + effect.locals + effect.operands - effect.consumed;
        match ins.op {
            Op::Jump => self.jump(ins.arg as usize, fuel),
            Op::Branch => {
                let cond = self.read(base);
                let yes = self.label + 1;
                let no = self.label + 2;
                writeln!(self.text, "    brif v{cond}, b{yes}, b{no}\nb{yes}:").unwrap();
                self.jump(pc + 1, fuel);
                writeln!(self.text, "b{no}:").unwrap();
                self.jump(ins.arg as usize, fuel);
            }
            Op::Call => {
                let max = self.constant(MAX_DEPTH as u64);
                let valid = self.value(format_args!("icmp.ult v2, v{max}"));
                let err = self.constant(DEPTH + pc as u64);
                self.guard(valid, err);
                let continuation = self.value(format_args!("symbol_addr @lam_word_{}", pc + 1));
                let output = self.address(base);
                self.store(self.frame, continuation);
                self.store(self.frame + 1, output);
                for i in 0..effect.consumed {
                    let v = self.read(base + i);
                    self.store(self.frame + self.locals + i, v);
                }
                let one = self.constant(1);
                let next = self.value(format_args!("iadd v2, v{one}"));
                let frame = self.address(self.frame);
                writeln!(
                    self.text,
                    "    return_call @lam_word_{}(v0, v{frame}, v{next}, v{fuel}, v4)",
                    ins.arg as usize + 1
                )
                .unwrap();
            }
            Op::Ret => {
                let back = self.value(format_args!("load.ptr v1"));
                let addr = self.address(1);
                let output = self.value(format_args!("load.ptr v{addr}"));
                let result = self.read(base);
                writeln!(self.text, "    store v{result}, v{output}").unwrap();
                let one = self.constant(1);
                let prev = self.value(format_args!("isub v2, v{one}"));
                let offset = self.constant(0_u64.wrapping_sub((self.frame * 8) as u64));
                let frame = self.value(format_args!("ptradd v1, v{offset}"));
                writeln!(
                    self.text,
                    "    return_call_indirect v{back}(v0, v{frame}, v{prev}, v{fuel}, v4) : {ABI}"
                )
                .unwrap();
            }
            Op::Return => {
                let slot = self.constant(u64::from(ins.arg));
                writeln!(self.text, "    return v{slot}").unwrap();
            }
            _ => return false,
        }
        true
    }

    fn instruction(&mut self, pc: usize, ins: WordInstruction, effect: WordEffect) {
        let base = self.locals + effect.locals + effect.operands - effect.consumed;
        let arg = ins.arg as usize;
        let v = match ins.op {
            Op::BytesParam
            | Op::WordsParam
            | Op::VecParam
            | Op::Vector
            | Op::Records
            | Op::Bind
            | Op::Leave
            | Op::Drop => return,
            Op::Scalar => {
                let v = self.constant(u64::from(ins.arg));
                self.store(HEADER + pc, v);
                return;
            }
            Op::Constant | Op::Borrow | Op::BorrowMut => self.constant(u64::from(ins.arg)),
            Op::Get | Op::Reborrow | Op::ReborrowMut => self.read(self.locals + arg),
            Op::Load => self.read(HEADER + arg - 1),
            Op::Set | Op::Store => {
                let v = self.read(base);
                let dst = if ins.op == Op::Set {
                    self.locals + arg
                } else {
                    HEADER + arg - 1
                };
                self.store(dst, v);
                return;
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
            | Op::Ge => self.binary(ins.op, pc, base),
            Op::Function | Op::Call | Op::Ret | Op::Return | Op::Branch | Op::Jump => {
                unreachable!("control-flow instructions terminate a block")
            }
            _ => {
                let receiver = if ins.op.uses_reference() {
                    self.read(self.locals + arg)
                } else {
                    self.constant(u64::from(ins.arg))
                };
                let address = self.address(base);
                let id = self.constant(pc as u64);
                let count = self.constant(effect.consumed as u64);
                let v = self.value(format_args!("call_indirect v4(v0, v{id}, v{receiver}, v{address}, v{count}) : (ptr, i64, i64, ptr, i64) -> i64 cc(c)"));
                let err = self.constant(FAILURE);
                let valid = self.value(format_args!("icmp.ne v{v}, v{err}"));
                self.guard(valid, err);
                v
            }
        };
        if effect.result.is_some() {
            self.store(base, v);
        }
    }

    fn binary(&mut self, op: Op, pc: usize, base: usize) -> usize {
        let a = self.read(base);
        let b = self.read(base + 1);
        let name = match op {
            Op::Add => "iadd",
            Op::Sub => "isub",
            Op::Mul => "imul",
            Op::Div => "udiv",
            Op::Rem => "urem",
            Op::Eq => "icmp.eq",
            Op::Ne => "icmp.ne",
            Op::Lt => "icmp.ult",
            Op::Le => "icmp.ule",
            Op::Gt => "icmp.ugt",
            Op::Ge => "icmp.uge",
            _ => unreachable!(),
        };
        if matches!(op, Op::Div | Op::Rem) {
            let zero = self.constant(0);
            let valid = self.value(format_args!("icmp.ne v{b}, v{zero}"));
            let err = self.constant(ZERO + pc as u64);
            self.guard(valid, err);
        }
        let v = self.value(format_args!("{name} v{a}, v{b}"));
        if matches!(op, Op::Add | Op::Sub | Op::Mul) {
            let limit = self.constant(u64::from(u32::MAX));
            let valid = self.value(format_args!("icmp.ule v{v}, v{limit}"));
            let err = self.constant(OVERFLOW + pc as u64);
            self.guard(valid, err);
        }
        if name.starts_with("icmp") {
            let one = self.constant(1);
            let zero = self.constant(0);
            self.value(format_args!("select v{v}, v{one}, v{zero}"))
        } else {
            v
        }
    }
}
