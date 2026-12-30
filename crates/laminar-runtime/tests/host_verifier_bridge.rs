//! Adversarial verifier replies must never authorize an unchecked frame layout.
use std::fmt::Write as _;

use laminar_core::lang::host::{HostProgram, WordOp, WordProgram};
use laminar_runtime::host::WordExecutable;

const CODE: [u32; 6] = [WordOp::Vector as u32, 0, 0, WordOp::Return as u32, 1, 2];
const OK: [u32; 13] = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0];

fn stub(checks: &str, response: &[u32]) -> anyhow::Result<WordExecutable> {
    let mut source = format!("fn main(src:u8[N])->Result<u32[_]>{{let mut out=Vec::new();{checks}");
    for word in response {
        write!(source, "out.push({word})?;")?;
    }
    source.push_str("Ok(out)}");
    let program = HostProgram::parse(&source, "main")?;
    WordExecutable::compile(program.integer().unwrap().bytecode().unwrap())
}

fn rejection(message: &str) -> Vec<u32> {
    std::iter::once(1)
        .chain(message.bytes().map(u32::from))
        .collect()
}

#[test]
fn snapshot_and_compiler_results_use_different_modes() -> anyhow::Result<()> {
    let reference = WordProgram::decode(&CODE).unwrap();
    let verifier = stub(
        "ensure(src.len()==32,1)?;
         ensure(src[0]==0,2)?;
         ensure(src[4]==0,3)?;
         ensure(src[8]==2,4)?;
         ensure(src[20]==24,5)?;
         ensure(src[28]==2,6)?;",
        &OK,
    )?;
    assert_eq!(verifier.verify_host(&CODE, None).unwrap(), reference);

    let compiler = stub("", &CODE)?;
    let verifier = stub(
        "ensure(src[0]==1,7)?;
         ensure(src[4]==3,8)?;
         ensure(src[5]==0,9)?;",
        &OK,
    )?;
    assert_eq!(
        compiler.compile_host_with(b"abc", &verifier).unwrap(),
        reference
    );
    let err = compiler.compile_host_with(b"ab", &verifier).unwrap_err();
    assert!(
        err.contains("running Laminar verifier: check 8 failed"),
        "{err}"
    );

    let verifier = stub("", &OK)?;
    let err = compiler.compile_host_with(b"ab", &verifier).unwrap_err();
    assert!(
        err.contains(
            "accepted bytecode rejected by Rust: host location out of range at program byte 2"
        ),
        "{err}"
    );
    let message = "host location out of range at program byte 2";
    let verifier = stub("", &rejection(message))?;
    assert_eq!(
        compiler.compile_host_with(b"ab", &verifier).unwrap_err(),
        message
    );
    Ok(())
}

#[test]
fn invalid_programs_reach_the_verifier_and_require_identical_errors() -> anyhow::Result<()> {
    let partial = [0x1234_5678];
    let verifier = stub(
        "ensure(src.len()==12,1)?;
         ensure(src[0]==1,2)?;
         ensure(src[4]==4,3)?;
         ensure(src[5]==3,4)?;
         ensure(src[6]==2,5)?;
         ensure(src[7]==1,6)?;
         ensure(src[8]==120,7)?;
         ensure(src[9]==86,8)?;
         ensure(src[10]==52,9)?;
         ensure(src[11]==18,10)?;",
        &rejection("partial instruction"),
    )?;
    assert_eq!(
        verifier
            .verify_host(&partial, Some(0x0102_0304))
            .unwrap_err(),
        "partial instruction"
    );
    let verifier = stub("", &OK)?;
    let err = verifier.verify_host(&[0, 0, 0], None).unwrap_err();
    assert!(
        err.contains("accepted bytecode rejected by Rust: unknown opcode 0"),
        "{err}"
    );

    let verifier = stub("", &rejection("partial instruction "))?;
    let err = verifier.verify_host(&partial, None).unwrap_err();
    assert!(err.contains("diagnostic mismatch"), "{err}");
    let err = verifier.verify_host(&CODE, None).unwrap_err();
    assert!(err.contains("rejected bytecode accepted by Rust"), "{err}");
    let verifier = stub("", &rejection(&"x".repeat(500)))?;
    let err = verifier.verify_host(&CODE, None).unwrap_err();
    assert!(err.contains(&"x".repeat(256)) && !err.contains(&"x".repeat(257)));
    Ok(())
}

#[test]
fn reject_missing_extra_or_malformed_reply_words() -> anyhow::Result<()> {
    for (reply, expected) in [
        (vec![], "omitted the status"),
        (vec![2], "invalid Laminar verifier status"),
        (vec![1, 256], "byte exceeds u8"),
        (vec![1, 255], "invalid UTF-8"),
        (vec![0, 0], "partial instruction effect"),
        (OK[..7].to_vec(), "expected 2 instruction effects, got 1"),
        (
            [OK.as_slice(), &[0; 6]].concat(),
            "expected 2 instruction effects, got 3",
        ),
    ] {
        let err = stub("", &reply)?.verify_host(&CODE, None).unwrap_err();
        assert!(err.contains(expected), "{err}");
    }
    Ok(())
}

#[test]
fn reject_each_divergent_frame_field_even_with_matching_record_counts() -> anyhow::Result<()> {
    for (field, value, expected) in [
        (1, 1, "effect mismatch"),
        (2, 1, "effect mismatch"),
        (3, 4, "effect mismatch"),
        (3, 5, "invalid result type"),
        (4, 1, "effect mismatch"),
        (5, 1, "effect mismatch"),
        (6, 0, "effect mismatch"),
        (6, 2, "invalid block flag"),
    ] {
        let mut reply = OK;
        reply[field] = value;
        let err = stub("", &reply)?.verify_host(&CODE, None).unwrap_err();
        assert!(
            err.contains(expected) && err.contains("instruction 0"),
            "{err}"
        );
    }
    Ok(())
}

#[cfg(target_pointer_width = "64")]
#[test]
fn unused_helper_can_have_more_than_u32_max_locals() -> anyhow::Result<()> {
    let mut words = CODE.to_vec();
    for (op, arg) in [
        (WordOp::Function, u32::MAX),
        (WordOp::Constant, 7),
        (WordOp::Bind, u32::MAX),
        (WordOp::Get, 0),
        (WordOp::Ret, 0),
    ] {
        words.extend([op as u32, arg, 0]);
    }
    let mut reply = OK.to_vec();
    reply.extend([0; 6]);
    reply.extend([0, 0, 1, u32::MAX, 0, 1]);
    reply.extend([1, 1, 0, u32::MAX, 0, 0]);
    reply.extend([0, 0, 1, 0, 1, 0]);
    reply.extend([1, 1, 0, 0, 1, 0]);
    let checked = stub("", &reply)?.verify_host(&words, None).unwrap();
    assert_eq!(checked, WordProgram::decode(&words).unwrap());
    assert_eq!(checked.effects()[5].locals, 1usize << 32);
    Ok(())
}
