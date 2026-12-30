//! Postfix map expressions emitted by a Laminar program. Verification is
//! independent of the compiler so malformed code cannot address host slots.
use super::{Instruction, Op};
use crate::lang::host::Cpu;

/// A verified, pure u32 map with read-only element and index operands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordMap {
    code: Vec<Instruction>,
    depth: usize,
}

impl WordMap {
    /// Require a single result, a bounded stack and valid source locations.
    pub fn decode(words: &[u32], source_len: usize) -> Result<Self, String> {
        let (records, rest) = words.as_chunks::<3>();
        if !rest.is_empty() {
            return Err("partial map instruction".into());
        }
        let mut code = Vec::with_capacity(records.len());
        let mut depth = 0;
        let mut peak = 0;
        for &[opcode, arg, byte] in records {
            let ins = Instruction {
                op: Op::try_from(opcode)?,
                arg,
                byte,
            };
            if byte as usize >= source_len {
                return Err(ins.error("map location out of range"));
            }
            match ins.op {
                Op::Constant => depth += 1,
                Op::Load if arg <= 1 => depth += 1,
                _ if (10..=20).contains(&opcode) && arg == 0 => {
                    if depth < 2 {
                        return Err(ins.error("map operand stack underflow"));
                    }
                    depth -= 1;
                }
                _ => return Err(ins.error("invalid map instruction")),
            }
            peak = peak.max(depth);
            if peak > 4096 {
                return Err(ins.error("map operand stack exceeds 4096 words"));
            }
            code.push(ins);
        }
        if depth != 1 {
            return Err(format!("expected one map result, found {depth}"));
        }
        Ok(Self { code, depth: peak })
    }

    /// Evaluate independent lanes in disjoint ranges. Errors are observed
    /// in lane order and the result is never partially published.
    pub fn run(&self, cpu: &Cpu, input: &[u32]) -> Result<Vec<u32>, String> {
        u32::try_from(input.len()).map_err(|_| "map length exceeds u32")?;
        let count = cpu.chunks(input.len()).max(1);
        let width = input.len().div_ceil(count).max(1);
        let mut result = vec![0; input.len()];
        Cpu::for_parts(result.chunks_mut(width), |part, out| {
            let mut stack = Vec::with_capacity(self.depth);
            for (j, dst) in out.iter_mut().enumerate() {
                let i = part * width + j;
                for ins in &self.code {
                    match ins.op {
                        Op::Constant => stack.push(ins.arg),
                        Op::Load => stack.push(if ins.arg == 0 { input[i] } else { i as u32 }),
                        _ => {
                            let b = stack.pop().unwrap();
                            let a = stack.pop().unwrap();
                            stack.push(ins.binary(a, b).map_err(|e| format!("{e}, lane {i}"))?);
                        }
                    }
                }
                *dst = stack.pop().unwrap();
            }
            Ok(())
        })?;
        Ok(result)
    }
}
