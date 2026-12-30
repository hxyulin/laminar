// Shared with standalone Rust. Only verified programs reach execute.
use super::Cpu;
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Maximum instructions retired by one invocation, including loop iterations.
    pub steps: u64,
    /// Maximum aggregate live length of owned vectors, in u32 elements.
    pub words: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            steps: 250_000_000,
            words: 4_194_304,
        }
    }
}

// Each instruction is one portable record: discriminant, argument, byte offset.
// Keep wire numbers explicit. Never reinterpret a word as a native enum.
macro_rules! opcodes {
    ($($name:ident = $code:literal),+ $(,)?) => {
        #[derive(Clone,Copy,Debug,PartialEq,Eq)]
        #[repr(u32)]
        pub enum Op { $($name=$code),+ }
        impl TryFrom<u32> for Op {
            type Error=String;
            fn try_from(word:u32)->Result<Self,String>{
                match word {
                    $($code=>Ok(Self::$name),)+
                    _=>Err(format!("unknown opcode {word}")),
                }
            }
        }
    }
}

opcodes! {
    Scalar=1, Vector=2, Constant=3, Load=4, Length=5, Index=6,
    Store=7, Write=8, Push=9, Add=10, Sub=11, Mul=12, Div=13, Rem=14,
    Eq=15, Ne=16, Lt=17, Le=18, Gt=19, Ge=20,
    Branch=21, Jump=22, Check=23, Return=24, CheckAt=25, Records=26, Cpu=27, Sort=28, Unique=29, Histogram=30, Scatter=31, Inclusive=32, Exclusive=33,
    Function=34, Call=35, Ret=36, Get=37, Set=38, Bind=39, Leave=40,
    BytesParam=41, WordsParam=42, VecParam=43, Borrow=44, BorrowMut=45,
    Reborrow=46, ReborrowMut=47, RefLength=48, RefIndex=49, RefWrite=50, RefPush=51, Drop=52,
    Truncate=53, RefTruncate=54, Pop=55, RefPop=56,
}

impl Op {
    #[must_use]
    pub fn uses_reference(self) -> bool {
        matches!(
            self,
            Self::RefLength
                | Self::RefIndex
                | Self::RefWrite
                | Self::RefPush
                | Self::RefTruncate
                | Self::RefPop
        )
    }

    // Number of immediate arguments to a CPU library call.
    #[must_use]
    pub fn arity(self) -> usize {
        match self {
            Self::Sort | Self::Unique => 1,
            Self::Histogram | Self::Scatter | Self::Inclusive | Self::Exclusive => 2,
            _ => 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Instruction {
    pub op: Op,
    pub arg: u32,
    pub byte: u32,
}

impl Instruction {
    #[must_use]
    pub fn error(self, message: &str) -> String {
        format!("{message} at program byte {}", self.byte)
    }

    pub(super) fn check(self, condition: u32, pos: Option<u32>) -> Result<(), String> {
        if condition == 0 {
            let detail = pos.map_or_else(String::new, |i| format!(" at source byte {i}"));
            return Err(self.error(&format!("check {} failed{detail}", self.arg)));
        }
        Ok(())
    }

    pub(super) fn binary(self, a: u32, b: u32) -> Result<u32, String> {
        match self.op {
            Op::Add => a.checked_add(b),
            Op::Sub => a.checked_sub(b),
            Op::Mul => a.checked_mul(b),
            Op::Div => a.checked_div(b),
            Op::Rem => a.checked_rem(b),
            Op::Eq => Some(u32::from(a == b)),
            Op::Ne => Some(u32::from(a != b)),
            Op::Lt => Some(u32::from(a < b)),
            Op::Le => Some(u32::from(a <= b)),
            Op::Gt => Some(u32::from(a > b)),
            Op::Ge => Some(u32::from(a >= b)),
            _ => unreachable!("verified binary operation"),
        }
        .ok_or_else(|| {
            self.error(if b == 0 && matches!(self.op, Op::Div | Op::Rem) {
                "division by zero"
            } else {
                "integer overflow"
            })
        })
    }
}

#[derive(Default)]
pub(super) struct Slot {
    scalar: u32,
    width: u32,
    pub(super) data: Vec<u32>,
}

impl Slot {
    pub(super) fn declared(ins: Instruction) -> Self {
        Self {
            width: if ins.op == Op::Records { ins.arg } else { 1 },
            scalar: ins.arg,
            data: Vec::new(),
        }
    }

    pub(super) fn len(&self) -> u32 {
        self.data.len() as u32 / self.width
    }

    pub(super) fn read(
        &self,
        ins: Instruction,
        src: Option<&[u8]>,
        i: usize,
    ) -> Result<u32, String> {
        let value = match src {
            Some(bytes) => bytes.get(i).copied().map(u32::from),
            None => self.data.get(i).copied(),
        };
        value.ok_or_else(|| ins.error(&format!("read index {i} out of bounds")))
    }

    pub(super) fn write(&mut self, ins: Instruction, i: usize, value: u32) -> Result<(), String> {
        *self
            .data
            .get_mut(i)
            .ok_or_else(|| ins.error(&format!("write index {i} out of bounds")))? = value;
        Ok(())
    }

    pub(super) fn pop(&mut self, ins: Instruction, used: &mut u32) -> Result<u32, String> {
        let value = self
            .data
            .pop()
            .ok_or_else(|| ins.error("cannot pop from empty vector"))?;
        *used -= 1;
        Ok(value)
    }

    pub(super) fn truncate(
        &mut self,
        ins: Instruction,
        requested: u32,
        used: &mut u32,
    ) -> Result<(), String> {
        let len = self.len();
        if requested > len {
            return Err(ins.error(&format!(
                "truncate length {requested} exceeds vector length {len}"
            )));
        }
        // Checking the element count first bounds the word offset by the
        // existing allocation, including for untrusted record widths.
        let words = requested * self.width;
        *used -= self.data.len() as u32 - words;
        self.data.truncate(words as usize);
        Ok(())
    }

    pub(super) fn push(
        &mut self,
        ins: Instruction,
        fields: impl ExactSizeIterator<Item = u32>,
        used: &mut u32,
        limit: u32,
    ) -> Result<(), String> {
        if fields.len() != self.width as usize {
            return Err(ins.error("invalid push width"));
        }
        if self.width > limit - *used {
            return Err(ins.error(&format!(
                "arena capacity {limit} words exceeded, need at least {}",
                u64::from(*used) + u64::from(self.width)
            )));
        }
        self.data
            .try_reserve(self.width as usize)
            .map_err(|e| ins.error(&e.to_string()))?;
        self.data.extend(fields);
        *used += self.width;
        Ok(())
    }
}

pub(super) fn library(
    cpu: &Cpu,
    ins: Instruction,
    slots: &mut [Slot],
    args: &[u32],
    used: &mut u32,
    limit: u32,
) -> Result<(), String> {
    let dst = ins.arg as usize;
    let input = &slots[args[0] as usize].data;
    let available = limit - (*used - slots[dst].data.len() as u32);
    let size = if ins.op == Op::Histogram {
        args[1]
    } else {
        input.len() as u32
    };
    if size > available && ins.op != Op::Unique {
        return Err(ins.error("library result exceeds arena capacity"));
    }
    let other = || &slots[args[1] as usize].data;
    let result = match ins.op {
        Op::Sort => cpu.radix_sort(input),
        Op::Unique => cpu.unique(input),
        Op::Histogram => cpu.histogram(input, args[1]),
        Op::Scatter => cpu.scatter(input, other()),
        Op::Inclusive | Op::Exclusive => {
            cpu.segmented_scan(input, other(), ins.op == Op::Inclusive)
        }
        _ => unreachable!(),
    }
    .map_err(|e| ins.error(&e))?;
    if result.len() > available as usize {
        return Err(ins.error("library result exceeds arena capacity"));
    }
    *used = limit - available + result.len() as u32;
    slots[dst].data = result;
    Ok(())
}

// Keep the caller's pending operands in place across each call. Arguments
// move into the callee's locals, and Ret leaves one result on the operand
// stack. The verifier checks each body relative to its own frame.
#[derive(Default)]
struct Frames {
    locals: Vec<u32>,
    base: usize,
    callers: Vec<(usize, usize)>,
}

impl Frames {
    fn call(
        &mut self,
        ins: Instruction,
        arity: usize,
        stack: &mut Vec<u32>,
        pc: usize,
    ) -> Result<usize, String> {
        if self.callers.len() >= 1024 {
            return Err(ins.error("call depth exceeds 1024"));
        }
        self.callers.push((pc, self.base));
        self.base = self.locals.len();
        self.locals.extend(stack.drain(stack.len() - arity..));
        Ok(ins.arg as usize + 1)
    }

    fn ret(&mut self) -> usize {
        self.locals.truncate(self.base);
        let (pc, base) = self.callers.pop().unwrap();
        self.base = base;
        pc
    }
}

pub(super) fn execute(
    code: &[Instruction],
    src: &[u8],
    limits: Limits,
) -> Result<Vec<u32>, String> {
    let n = u32::try_from(src.len()).map_err(|_| "input length exceeds u32")?;
    let mut slots = vec![Slot::default()];
    let mut stack = Vec::<u32>::new();
    let mut pc = 0;
    let mut frames = Frames::default();
    let mut cpu = None;
    let mut used = 0u32;
    for _ in 0..limits.steps {
        let ins = code[pc];
        // A reference always names an entry slot, including through reborrows.
        // A vector may move its allocation without invalidating this handle.
        let slot = if ins.op.uses_reference() {
            frames.locals[frames.base + ins.arg as usize] as usize
        } else {
            ins.arg as usize
        };
        pc += 1;
        match ins.op {
            Op::Scalar | Op::Vector | Op::Records => slots.push(Slot::declared(ins)),
            Op::Cpu => cpu = Some(Cpu::new()?),
            op if op.arity() != 0 => {
                library(
                    cpu.as_ref().unwrap(),
                    ins,
                    &mut slots,
                    &stack,
                    &mut used,
                    limits.words,
                )?;
                stack.clear();
            }
            Op::Function => unreachable!("verified function boundary"),
            Op::BytesParam | Op::WordsParam | Op::VecParam => {}
            Op::Call => pc = frames.call(ins, code[slot].arg as usize, &mut stack, pc)?,
            Op::Ret => pc = frames.ret(),
            Op::Drop => {
                stack.pop();
            }
            Op::Bind => frames.locals.push(stack.pop().unwrap()),
            Op::Leave => frames.locals.truncate(frames.locals.len() - slot),
            Op::Get | Op::Reborrow | Op::ReborrowMut => {
                stack.push(frames.locals[frames.base + slot]);
            }
            Op::Set => frames.locals[frames.base + slot] = stack.pop().unwrap(),
            Op::Constant | Op::Borrow | Op::BorrowMut => stack.push(ins.arg),
            Op::Load => stack.push(slots[slot].scalar),
            Op::Length | Op::RefLength => stack.push(if slot == 0 { n } else { slots[slot].len() }),
            Op::Index | Op::RefIndex => {
                let i = stack.pop().unwrap() as usize;
                stack.push(slots[slot].read(ins, (slot == 0).then_some(src), i)?);
            }
            Op::Store => slots[slot].scalar = stack.pop().unwrap(),
            Op::Write | Op::RefWrite => {
                let value = stack.pop().unwrap();
                let i = stack.pop().unwrap() as usize;
                slots[slot].write(ins, i, value)?;
            }
            Op::Push | Op::RefPush => {
                // A helper may have caller operands below this value.
                let fields = stack.drain(stack.len() - slots[slot].width as usize..);
                slots[slot].push(ins, fields, &mut used, limits.words)?;
            }
            Op::Truncate | Op::RefTruncate => {
                slots[slot].truncate(ins, stack.pop().unwrap(), &mut used)?;
            }
            Op::Pop | Op::RefPop => stack.push(slots[slot].pop(ins, &mut used)?),
            Op::Branch => {
                if stack.pop() == Some(0) {
                    pc = slot;
                }
            }
            Op::Jump => pc = slot,
            Op::Check | Op::CheckAt => {
                let pos = (ins.op == Op::CheckAt).then(|| stack.pop().unwrap());
                ins.check(stack.pop().unwrap(), pos)?;
            }
            Op::Return => return Ok(std::mem::take(&mut slots[slot].data)),
            _ => {
                let b = stack.pop().unwrap();
                let a = stack.pop().unwrap();
                stack.push(ins.binary(a, b)?);
            }
        }
    }
    Err(code[pc].error("instruction budget exhausted"))
}
