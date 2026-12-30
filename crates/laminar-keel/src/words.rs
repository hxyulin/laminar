//! Native execution of verified sequential programs. Keel owns the control
//! flow. Only checked storage and explicit CPU operations cross the host ABI.
use std::ffi::c_void;

use anyhow::{Context as _, anyhow, bail, ensure};
use laminar_core::lang::host::{WordLimits, WordProgram, WordStorage};

mod lower;

const FUEL: u64 = 1 << 32;
const DEPTH: u64 = 2 << 32;
const OVERFLOW: u64 = 3 << 32;
const ZERO: u64 = 4 << 32;
const MAX_DEPTH: usize = 1024;
const FAILURE: u64 = u64::MAX;

// Lowering can produce hundreds of text bytes per input instruction. Keep
// this budget independent of the invocation limits for the resulting code.
const LOWERING_LIMITS: WordLimits = WordLimits {
    steps: 1_000_000_000,
    words: 16 * 1024 * 1024,
};

// Every block has the same ABI. The last argument is an explicit function
// pointer, so generated text contains no process addresses or linker imports.
type Service = unsafe extern "C" fn(*mut c_void, u64, u64, *const u64, u64) -> u64;
type Entry = unsafe extern "C" fn(*mut c_void, *mut u64, u64, u64, Service) -> u64;

struct Invocation<'a> {
    storage: WordStorage<'a>,
    error: Option<String>,
}

unsafe extern "C" fn service(
    state: *mut c_void,
    pc: u64,
    slot: u64,
    args: *const u64,
    count: u64,
) -> u64 {
    // SAFETY: run_with_limits supplies one live, exclusively accessed
    // invocation. Each call is synchronous and the storage never retains args.
    let state = unsafe { &mut *state.cast::<Invocation<'_>>() };
    // SAFETY: the emitter materializes exactly the verified operand suffix
    // before the call, in a frame allocated separately from the invocation.
    let words = unsafe { std::slice::from_raw_parts(args, count as usize) };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        state.storage.service(pc as usize, slot as u32, words)
    }));
    state.error = Some(match result {
        Ok(Ok(word)) => return u64::from(word),
        Ok(Err(err)) => err,
        Err(_) => "native word storage service panicked".into(),
    });
    FAILURE
}

fn assemble(text: &str) -> anyhow::Result<keel_jit::compile::Object> {
    let module = keel_ir::parse(text).map_err(|e| anyhow!("parsing sequential Keel IR: {e}"))?;
    keel_ir::verify_module(&module).map_err(|e| anyhow!("verifying sequential Keel IR: {e:?}"))?;
    keel_jit::compile::module(&module, &keel_jit::compile::CompileOptions::default())
        .map_err(|e| anyhow!("compiling sequential Keel IR: {e}"))
}

// Keel returns a semantic link unit on macOS and ELF bytes on Linux.
#[cfg(target_os = "macos")]
fn encode_object(object: keel_jit::compile::Object) -> anyhow::Result<Vec<u8>> {
    object
        .encode()
        .map_err(|e| anyhow!("encoding sequential object: {e}"))
}

#[cfg(target_os = "macos")]
fn decode_object(bytes: &[u8]) -> anyhow::Result<keel_jit::compile::Object> {
    keel_jit::compile::Object::decode(bytes).map_err(|e| anyhow!("decoding sequential object: {e}"))
}

#[cfg(target_os = "linux")]
#[expect(
    clippy::unnecessary_wraps,
    reason = "the macOS encoder can reject an object"
)]
fn encode_object(object: keel_jit::compile::Object) -> anyhow::Result<Vec<u8>> {
    Ok(object)
}

#[cfg(target_os = "linux")]
#[expect(
    clippy::unnecessary_wraps,
    reason = "the macOS decoder can reject an object"
)]
fn decode_object(bytes: &[u8]) -> anyhow::Result<keel_jit::compile::Object> {
    Ok(bytes.to_vec())
}

/// A native image owns its code and can be invoked repeatedly with fresh data.
pub struct KeelWordProgram {
    program: WordProgram,
    entry: Entry,
    frame_words: usize,
    _image: keel_jit::Jit,
}

impl KeelWordProgram {
    /// Lower the verified control flow to portable, deterministic Keel SSA.
    pub fn emit_ir(program: &WordProgram) -> anyhow::Result<String> {
        lower::emit(program).map(|(text, _)| text)
    }

    /// Run a compiled Laminar lowerer and check its output against the
    /// independent Rust emitter before returning the Laminar-generated text.
    pub fn emit_ir_with(program: &WordProgram, lowerer: &Self) -> anyhow::Result<String> {
        lowerer.checked_lowering(program).map(|(text, _)| text)
    }

    fn checked_lowering(&self, program: &WordProgram) -> anyhow::Result<(String, usize)> {
        // Pass the same portable triples that a compiler writes, without
        // supplying any precomputed control flow or frame layout.
        ensure!(
            program.instruction_count() <= u32::MAX as usize / 12,
            "Laminar lowerer input exceeds u32 bytes"
        );
        let input: Vec<u8> = program
            .words()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let output = self
            .run_with_limits(&input, LOWERING_LIMITS)
            .map_err(|e| anyhow!("running Laminar Keel lowerer: {e}"))?;
        let (&frame, words) = output
            .split_first()
            .context("Laminar Keel lowerer omitted the frame size")?;
        let (reference, expected_frame) = lower::emit(program)?;
        ensure!(
            frame as usize == expected_frame,
            "Laminar Keel frame size mismatch: expected {expected_frame} slots, got {frame}"
        );
        let mut bytes = Vec::with_capacity(words.len());
        for (offset, &word) in words.iter().enumerate() {
            bytes.push(
                u8::try_from(word)
                    .map_err(|_| anyhow!("Laminar Keel IR byte {offset} exceeds u8: {word}"))?,
            );
        }
        let text = String::from_utf8(bytes)
            .map_err(|e| anyhow!("invalid UTF-8 in Laminar Keel IR: {}", e.utf8_error()))?;
        // Keel's verifier checks SSA, but cannot prove that raw pointers
        // respect the private frame and callback contracts of this runtime.
        if text != reference {
            let at = text
                .bytes()
                .zip(reference.bytes())
                .take_while(|(a, b)| a == b)
                .count();
            let excerpt = |s: &str| {
                let range = at.saturating_sub(16)..s.len().min(at + 32);
                String::from_utf8_lossy(&s.as_bytes()[range]).into_owned()
            };
            bail!(
                "Laminar Keel IR mismatch at byte {at}: expected {:?}, got {:?}",
                excerpt(&reference),
                excerpt(&text)
            );
        }
        Ok((text, frame as usize))
    }

    /// Compile the checked output of a native Laminar lowerer.
    pub fn compile_with(program: &WordProgram, lowerer: &Self) -> anyhow::Result<Self> {
        let (text, frame_words) = lowerer.checked_lowering(program)?;
        Self::load(program, assemble(&text)?, frame_words)
    }

    pub fn compile(program: &WordProgram) -> anyhow::Result<Self> {
        let (text, frame_words) = lower::emit(program)?;
        Self::load(program, assemble(&text)?, frame_words)
    }

    /// Compile without loading. The bytes hold the frame size and a native
    /// object that [`Self::from_object`] can load in another process.
    pub fn compile_object(program: &WordProgram) -> anyhow::Result<Vec<u8>> {
        let (text, frame_words) = lower::emit(program)?;
        let object = encode_object(assemble(&text)?)?;
        let mut bytes = (frame_words as u64).to_le_bytes().to_vec();
        bytes.extend(object);
        Ok(bytes)
    }

    /// Load the output of [`Self::compile_object`].
    ///
    /// # Safety
    /// `bytes` must be the unmodified result of `compile_object` for this
    /// `program`, produced by the same build of this crate on this target.
    /// The object runs as native code and relies on that build's private ABI.
    pub unsafe fn from_object(program: &WordProgram, bytes: &[u8]) -> anyhow::Result<Self> {
        let (frame, object) = bytes
            .split_first_chunk()
            .context("native word object omits the frame size")?;
        let frame_words = usize::try_from(u64::from_le_bytes(*frame))?;
        Self::load(program, decode_object(object)?, frame_words)
    }

    fn load(
        program: &WordProgram,
        object: keel_jit::compile::Object,
        frame_words: usize,
    ) -> anyhow::Result<Self> {
        let image = keel_jit::Jit::new(keel_jit::Options {
            arena_size: 32 << 20,
            ..Default::default()
        })
        .map_err(|e| anyhow!("initializing sequential image: {e}"))?;
        image
            .load(vec![keel_jit::Unit::Object {
                name: "laminar_words.o".into(),
                object,
            }])
            .map_err(|e| anyhow!("loading sequential image: {e}"))?;
        let address = image
            .lookup(&super::native_symbol_name("lam_word_0"))
            .context("missing native word entry")?;
        ensure!(address != 0, "null native word entry");
        // SAFETY: Every path provides the exact private emitter output for
        // this program, including lam_word_0 with the C signature above.
        // The caller of from_object vouches for objects from another process.
        // The JIT stays alive for every call through entry.
        let entry = unsafe { std::mem::transmute::<usize, Entry>(address as usize) };
        Ok(Self {
            program: program.clone(),
            entry,
            frame_words,
            _image: image,
        })
    }

    pub fn run(&self, input: &[u8]) -> Result<Vec<u32>, String> {
        self.run_with_limits(input, WordLimits::default())
    }

    pub fn run_with_limits(&self, input: &[u8], limits: WordLimits) -> Result<Vec<u32>, String> {
        let mut state = Invocation {
            storage: WordStorage::new(&self.program, input, limits)?,
            error: None,
        };
        // Reserve the address range once. Only reached frames are touched.
        let mut frames = Vec::<u64>::new();
        frames
            .try_reserve_exact(
                self.frame_words
                    .checked_mul(MAX_DEPTH + 1)
                    .ok_or("native frame allocation overflow")?,
            )
            .map_err(|e| e.to_string())?;
        // SAFETY: Each block uses constant offsets within the frame computed
        // from verified stack effects. Binds, declarations, argument copies
        // and call continuations initialize each slot before its first read.
        // Generated calls check the depth before advancing the frame pointer.
        let result = unsafe {
            (self.entry)(
                std::ptr::from_mut(&mut state).cast(),
                frames.as_mut_ptr(),
                0,
                limits.steps,
                service,
            )
        };
        if result == FAILURE {
            return Err(state
                .error
                .unwrap_or_else(|| "native storage failure".into()));
        }
        let low = result as u32;
        let message = match result & !u64::from(u32::MAX) {
            0 => return state.storage.finish(low),
            FUEL => "instruction budget exhausted",
            DEPTH => "call depth exceeds 1024",
            OVERFLOW => "integer overflow",
            ZERO => "division by zero",
            _ => return Err("invalid native status".into()),
        };
        let ins = self
            .program
            .instructions()
            .get(low as usize)
            .ok_or("invalid native error offset")?;
        Err(ins.error(message))
    }
}
