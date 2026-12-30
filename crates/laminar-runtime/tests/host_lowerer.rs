//! The native ABI accepts only the exact lowering of the verified program.
use std::fmt::Write as _;

use laminar_core::lang::host::{HostProgram, WordOp, WordProgram};
use laminar_runtime::host::{CPU_USES_KEEL, WordExecutable};

fn target() -> anyhow::Result<WordProgram> {
    WordProgram::decode(&[
        WordOp::Vector as u32,
        0,
        0x1234_5678,
        WordOp::Return as u32,
        1,
        0x90ab_cdef,
    ])
    .map_err(anyhow::Error::msg)
}

// Two private slots, one vector declaration and one spare operand slot.
const FRAME: u32 = 4;

fn lowerer(reply: impl IntoIterator<Item = u32>) -> anyhow::Result<WordExecutable> {
    let mut source = String::from(
        "fn main(src:u8[N])->Result<u32[_]>{
            let mut out=Vec::new();
            ensure(src.len()==24,10)?;
            ensure(src[0]==2,11)?;
            ensure(src[8]==120,12)?;
            ensure(src[11]==18,13)?;
            ensure(src[12]==24,14)?;
            ensure(src[16]==1,15)?;
            ensure(src[20]==239,16)?;
            ensure(src[23]==144,17)?;",
    );
    for word in reply {
        write!(source, "out.push({word})?;")?;
    }
    source.push_str("Ok(out)}");
    let program = HostProgram::parse(&source, "main")?;
    WordExecutable::compile(program.integer().unwrap().bytecode().unwrap())
}

#[test]
fn verified_text_can_be_emitted_and_loaded() -> anyhow::Result<()> {
    let program = target()?;
    if !CPU_USES_KEEL {
        let emitter = lowerer([])?;
        let err = WordExecutable::emit_keel_with(&program, &emitter).unwrap_err();
        assert!(err.to_string().contains("requires the Keel CPU backend"));
        let err = WordExecutable::compile_with(&program, &emitter)
            .err()
            .unwrap();
        assert!(err.to_string().contains("requires the Keel CPU backend"));
        return Ok(());
    }
    let reference = WordExecutable::emit_keel(&program)?;
    let emitter = lowerer([FRAME].into_iter().chain(reference.bytes().map(u32::from)))?;
    assert_eq!(
        WordExecutable::emit_keel_with(&program, &emitter)?,
        reference
    );
    let compiled = WordExecutable::compile_with(&program, &emitter)?;
    assert_eq!(compiled.run(b""), program.run(b""));
    Ok(())
}

#[test]
fn reject_inconsistent_frame_and_text_before_loading() -> anyhow::Result<()> {
    if !CPU_USES_KEEL {
        return Ok(());
    }
    let program = target()?;
    let reference = WordExecutable::emit_keel(&program)?;
    let mut wrong_frame = vec![FRAME + 1];
    wrong_frame.extend(reference.bytes().map(u32::from));
    let mut trailing = vec![FRAME];
    trailing.extend(reference.bytes().map(u32::from));
    trailing.push(10);
    for (reply, expected) in [
        (vec![], "omitted the frame size".to_owned()),
        (wrong_frame, "frame size mismatch".to_owned()),
        (vec![FRAME, 102, 256], "byte 1 exceeds u8".to_owned()),
        (vec![FRAME, 255], "invalid UTF-8".to_owned()),
        (vec![FRAME, 102], "IR mismatch at byte 1".to_owned()),
        (vec![FRAME, 102, 99], "IR mismatch at byte 1".to_owned()),
        (trailing, format!("IR mismatch at byte {}", reference.len())),
    ] {
        let emitter = lowerer(reply)?;
        let err = WordExecutable::compile_with(&program, &emitter)
            .err()
            .unwrap();
        assert!(err.to_string().contains(&expected), "{err}");
        let emit_err = WordExecutable::emit_keel_with(&program, &emitter).unwrap_err();
        assert_eq!(emit_err.to_string(), err.to_string());
    }
    Ok(())
}

fn seed(source: &str) -> anyhow::Result<WordProgram> {
    let program = HostProgram::parse(source, "main")?;
    Ok(program.integer().unwrap().bytecode().unwrap().clone())
}

#[test]
fn laminar_lowers_itself_and_the_frontend_from_triples() -> anyhow::Result<()> {
    if !CPU_USES_KEEL {
        return Ok(());
    }
    let source = include_str!("../../../host/compiler/keel.lam");
    let frontend_source = include_str!("../../../examples/host/bootstrap.lam");
    let lowerer = seed(source)?;
    let frontend = seed(frontend_source)?;
    let initial = WordExecutable::compile(&lowerer)?;
    let rebuilt = WordExecutable::compile_with(&lowerer, &initial)?;
    let native = WordExecutable::compile_with(&frontend, &rebuilt)?;
    for (text, reference) in [(source, &lowerer), (frontend_source, &frontend)] {
        let compiled = native
            .compile_host(text.as_bytes())
            .map_err(anyhow::Error::msg)?;
        assert_eq!(compiled.instruction_count(), reference.instruction_count());
        for (a, b) in compiled.instructions().iter().zip(reference.instructions()) {
            assert_eq!(a, b);
        }
        WordExecutable::emit_keel_with(&compiled, &rebuilt)?;
    }
    for (text, input) in [
        (
            include_str!("../../../examples/host/vocabulary.lam"),
            &b"banana"[..],
        ),
        (
            include_str!("../../../examples/host/token_spans.lam"),
            b" 12+3 *",
        ),
        (
            include_str!("../../../examples/host/line_lengths.lam"),
            b"abc\nxyz",
        ),
        (
            include_str!("../../../examples/host/functions.lam"),
            &[18, 27],
        ),
        (
            r#"fn main(src:u8[N])->Result<u32[_]>{
            let mut out=Vec::new();
            out.push_str("abc")?;
            out.push(check(&mut out,src[0]))?;
            Ok(out)
        }
        fn check(dst:&mut Vec<u32>,x:u32)->u32{
            dst.truncate(2)?;
            let n=dst.pop()?;
            dst[0]=n+x;
            return n%x;
        }"#,
            &[0],
        ),
    ] {
        let program = native
            .compile_host(text.as_bytes())
            .map_err(anyhow::Error::msg)?;
        let executable = WordExecutable::compile_with(&program, &rebuilt)?;
        assert_eq!(executable.run(input), seed(text)?.run(input));
    }
    Ok(())
}
