//! Per-invocation storage for native sequential code. Generated code carries
//! integer slot handles, so growing a vector never invalidates a native pointer.
use super::{
    Cpu, Limits, Op, WordProgram,
    vm::{self, Slot},
};

/// Checked input, owned vectors and CPU for a single native invocation.
pub struct WordStorage<'a> {
    program: &'a WordProgram,
    src: &'a [u8],
    slots: Vec<Slot>,
    cpu: Option<Cpu>,
    used: u32,
    limit: u32,
}

impl<'a> WordStorage<'a> {
    /// Reserve the slot numbers from the verified declaration prefix. CPU
    /// construction occurs only when the generated code executes that statement.
    pub fn new(program: &'a WordProgram, src: &'a [u8], limits: Limits) -> Result<Self, String> {
        u32::try_from(src.len()).map_err(|_| "input length exceeds u32")?;
        let declarations = program
            .0
            .iter()
            .copied()
            .take_while(|ins| matches!(ins.op, Op::Scalar | Op::Vector | Op::Records));
        let slots = std::iter::once(Slot::default())
            .chain(declarations.map(Slot::declared))
            .collect();
        Ok(Self {
            program,
            src,
            slots,
            cpu: None,
            used: 0,
            limit: limits.words,
        })
    }

    /// Execute one checked storage operation. The native caller supplies the
    /// resolved entry slot and zero-extended operands in source order. Statements
    /// return zero. Instruction positions always come from the verified program.
    pub fn service(&mut self, pc: usize, receiver: u32, args: &[u64]) -> Result<u32, String> {
        let ins = *self.program.0.get(pc).ok_or("invalid native instruction")?;
        if args.iter().any(|&word| word > u64::from(u32::MAX)) {
            return Err(ins.error("native operand exceeds u32"));
        }
        match (ins.op, args) {
            (Op::Cpu, []) => self.cpu = Some(Cpu::new()?),
            (Op::Check, &[condition]) => ins.check(condition as u32, None)?,
            (Op::CheckAt, &[condition, at]) => ins.check(condition as u32, Some(at as u32))?,
            (op, _) if op.arity() != 0 => {
                let cpu = self.cpu.as_ref().ok_or_else(|| ins.error("missing CPU"))?;
                // The verifier checked that each immediate refers to an owned
                // word vector, except the literal bin count for a histogram.
                let count = op.arity();
                let mut values = [0; 2];
                if args.len() != count {
                    return Err(ins.error("invalid CPU argument count"));
                }
                for (i, &arg) in args.iter().enumerate() {
                    values[i] = self.program.0[pc - count + i].arg;
                    if arg != u64::from(values[i]) {
                        return Err(ins.error("invalid CPU argument"));
                    }
                }
                vm::library(
                    cpu,
                    ins,
                    &mut self.slots,
                    &values[..count],
                    &mut self.used,
                    self.limit,
                )?;
            }
            _ => {
                let id = receiver as usize;
                let slot = self
                    .slots
                    .get_mut(id)
                    .ok_or_else(|| ins.error("invalid native slot"))?;
                if ins.op.uses_reference() {
                    if id != 0 && self.program.0[id - 1].op != Op::Vector {
                        return Err(ins.error("expected a word vector"));
                    }
                } else if receiver != ins.arg {
                    return Err(ins.error("incorrect native slot"));
                }
                match (ins.op, args) {
                    (Op::Length | Op::RefLength, []) => {
                        return Ok(if id == 0 {
                            self.src.len() as u32
                        } else {
                            slot.len()
                        });
                    }
                    (Op::Index | Op::RefIndex, &[i]) => {
                        return slot.read(ins, (id == 0).then_some(self.src), i as usize);
                    }
                    _ if id == 0 => return Err(ins.error("cannot modify the source")),
                    (Op::Write | Op::RefWrite, &[i, value]) => {
                        slot.write(ins, i as usize, value as u32)?;
                    }
                    (Op::Push | Op::RefPush, fields) => {
                        slot.push(
                            ins,
                            fields.iter().map(|&x| x as u32),
                            &mut self.used,
                            self.limit,
                        )?;
                    }
                    (Op::Truncate | Op::RefTruncate, &[n]) => {
                        slot.truncate(ins, n as u32, &mut self.used)?;
                    }
                    (Op::Pop | Op::RefPop, []) => return slot.pop(ins, &mut self.used),
                    _ => return Err(ins.error("invalid native storage operation")),
                }
            }
        }
        Ok(0)
    }

    /// Consume the arena and move the result words out without copying.
    pub fn finish(mut self, slot: u32) -> Result<Vec<u32>, String> {
        let id = slot as usize;
        if id == 0
            || id >= self.slots.len()
            || !matches!(self.program.0[id - 1].op, Op::Vector | Op::Records)
        {
            return Err("invalid native result slot".into());
        }
        Ok(std::mem::take(&mut self.slots[id].data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn program(ops: &[(Op, u32)]) -> WordProgram {
        let words = ops
            .iter()
            .enumerate()
            .flat_map(|(pc, &(op, arg))| [op as u32, arg, pc as u32])
            .collect::<Vec<_>>();
        WordProgram::decode(&words).unwrap()
    }

    #[test]
    fn invalid_native_operands_leave_the_record_and_budget_intact() -> Result<(), String> {
        let code = program(&[
            (Op::Records, 2),
            (Op::Constant, 8),
            (Op::Constant, 9),
            (Op::Push, 1),
            (Op::Return, 1),
        ]);
        let mut arena = WordStorage::new(&code, &[], Limits { words: 2, steps: 5 })?;
        assert!(arena.service(usize::MAX, 1, &[]).is_err());
        assert!(arena.service(3, 0, &[8, 9]).is_err());
        assert!(arena.service(3, 1, &[8]).is_err());
        assert!(arena.service(3, 1, &[8, 1 << 32]).is_err());
        arena.service(3, 1, &[8, 9])?;
        assert!(arena.service(3, 1, &[7, 6]).is_err());
        assert_eq!(arena.finish(1)?, code.run(&[])?);
        Ok(())
    }

    #[test]
    fn references_must_resolve_to_an_appropriate_entry_slot() -> Result<(), String> {
        let code = program(&[
            (Op::Scalar, 1),
            (Op::Records, 1),
            (Op::Vector, 0),
            (Op::Return, 3),
            (Op::Function, 1),
            (Op::VecParam, 0),
            (Op::Constant, 4),
            (Op::RefPush, 0),
            (Op::RefLength, 0),
            (Op::Ret, 0),
        ]);
        let mut arena = WordStorage::new(&code, b"ab", Limits::default())?;
        for bad in [0, 1, 2, u32::MAX] {
            assert!(arena.service(7, bad, &[4]).is_err());
        }
        arena.service(7, 3, &[4])?;
        assert_eq!(arena.service(8, 3, &[])?, 1);
        assert_eq!(arena.finish(3)?, [4]);
        Ok(())
    }

    #[test]
    fn native_library_call_needs_cpu_and_verified_immediates() -> Result<(), String> {
        let code = program(&[
            (Op::Vector, 0),
            (Op::Cpu, 0),
            (Op::Constant, 1),
            (Op::Constant, 2),
            (Op::Histogram, 1),
            (Op::Return, 1),
        ]);
        let mut arena = WordStorage::new(&code, &[], Limits::default())?;
        assert!(arena.service(4, 1, &[1, 2]).is_err());
        arena.service(1, 0, &[])?;
        assert!(arena.service(4, 1, &[1]).is_err());
        assert!(arena.service(4, 1, &[99, 2]).is_err());
        assert!(arena.service(4, 1, &[1, 7]).is_err());
        arena.service(4, 1, &[1, 2])?;
        assert_eq!(arena.finish(1)?, code.run(&[])?);
        Ok(())
    }
}
