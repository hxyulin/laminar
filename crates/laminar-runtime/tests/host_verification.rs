//! Verify portable snapshots before execution, including bodies nobody calls.
use laminar_core::lang::host::{HostProgram, WordOp as Op, WordProgram};
use laminar_runtime::host::WordExecutable;

const VERIFIER: &str = include_str!("../../../host/compiler/verify.lam");

fn seed(source: &str) -> anyhow::Result<WordProgram> {
    let parsed = HostProgram::parse(source, "main")?;
    Ok(parsed.integer().unwrap().bytecode().unwrap().clone())
}

fn snapshot(ops: &[(Op, u32)]) -> Vec<u32> {
    ops.iter()
        .enumerate()
        .flat_map(|(pc, &(op, arg))| [op as u32, arg, 10 * pc as u32 + 7])
        .collect()
}

// Return the decision so callers can also check that a fixture exercised
// the intended path. Keep failure output small even for the compiler itself.
fn compare(
    verifier: &WordExecutable,
    words: &[u32],
    len: Option<usize>,
) -> Result<WordProgram, String> {
    let expected = match len {
        Some(size) => WordProgram::decode_host(words, size),
        None => WordProgram::decode(words),
    };
    let actual = verifier.verify_host(words, len);
    assert_eq!(
        actual.as_ref().err(),
        expected.as_ref().err(),
        "snapshot prefix {:?}, length {len:?}",
        &words[..words.len().min(48)]
    );
    if let (Ok(a), Ok(b)) = (&actual, &expected) {
        assert_eq!(a.instruction_count(), b.instruction_count());
        assert_eq!(a.effects().len(), b.effects().len());
        for (pc, (left, right)) in a.effects().iter().zip(b.effects()).enumerate() {
            assert_eq!(left, right, "typed effect at instruction {pc}");
        }
        assert_eq!(a.instructions(), b.instructions());
    }
    actual
}

#[test]
fn compiler_passes_and_held_out_sources_cover_every_opcode() -> anyhow::Result<()> {
    let verifier = WordExecutable::compile(&seed(VERIFIER)?)?;
    let mut seen = [false; Op::RefPop as usize + 1];
    for source in [
        VERIFIER,
        include_str!("../../../examples/host/bootstrap.lam"),
        include_str!("../../../host/compiler/keel.lam"),
        include_str!("../../../examples/host/line_lengths.lam"),
        include_str!("../../../examples/host/token_spans.lam"),
        include_str!("../../../examples/host/vocabulary.lam"),
        "fn main(src:u8[N])->Result<u32[_]>{
            let mut v=Vec::new();
            let mut keys=Vec::new();
            let cpu=Cpu::new()?;
            v.push(src.len())?;
            keys.push(0)?;
            v=cpu.scatter(&v,&keys)?;
            v=cpu.segmented_inclusive_scan(&v,&keys)?;
            v=cpu.segmented_exclusive_scan(&v,&keys)?;
            keys=cpu.histogram(&keys,2)?;
            v.push(keys.pop()?)?;
            Ok(v)
        }",
    ] {
        let program = seed(source)?;
        let checked =
            compare(&verifier, &program.words(), Some(source.len())).map_err(anyhow::Error::msg)?;
        for ins in checked.instructions() {
            seen[ins.op as usize] = true;
        }
    }
    for (opcode, covered) in seen.iter().enumerate().skip(1) {
        assert!(covered, "missing valid case for opcode {opcode}");
    }
    Ok(())
}

#[test]
fn snapshots_and_source_offsets_have_distinct_validation_rules() -> anyhow::Result<()> {
    let verifier = WordExecutable::compile(&seed(VERIFIER)?)?;
    let mut words = snapshot(&[(Op::Vector, 0), (Op::Return, 1)]);
    for end in 0..words.len() {
        assert!(compare(&verifier, &words[..end], None).is_err());
    }
    for len in [0, 7, 8, 17, 18] {
        assert_eq!(compare(&verifier, &words, Some(len)).is_ok(), len > 17);
    }
    words[5] = u32::MAX;
    assert!(compare(&verifier, &words, None).is_ok());
    assert!(compare(&verifier, &words, Some(u32::MAX as usize)).is_err());
    // Operand errors precede source range checks. Broken record boundaries
    // precede unknown opcodes, which in turn precede body verification.
    words[4] = 0;
    assert_eq!(
        compare(&verifier, &words, Some(0)).unwrap_err(),
        "expected owned vector at program byte 4294967295"
    );
    words.extend([u32::MAX, 0, 0]);
    assert_eq!(
        compare(&verifier, &words, None).unwrap_err(),
        "unknown opcode 4294967295"
    );
    words.push(0);
    assert_eq!(
        compare(&verifier, &words, None).unwrap_err(),
        "partial instruction"
    );
    Ok(())
}

#[test]
fn unused_signatures_remain_sparse_and_every_body_is_checked() -> anyhow::Result<()> {
    let verifier = WordExecutable::compile(&seed(VERIFIER)?)?;
    let mut words = snapshot(&[
        (Op::Vector, 0),
        (Op::Return, 1),
        (Op::Function, u32::MAX),
        (Op::WordsParam, u32::MAX - 1),
        (Op::Constant, 0),
        (Op::Bind, u32::MAX),
        (Op::Leave, 1),
        (Op::RefLength, u32::MAX - 1),
        (Op::Ret, 0),
    ]);
    #[cfg(target_pointer_width = "64")]
    {
        let checked = compare(&verifier, &words, None).unwrap();
        assert_eq!(checked.effects()[6].locals, 1usize << 32);
    }
    words[3 * 3 + 1] = u32::MAX;
    assert_eq!(
        compare(&verifier, &words, None).unwrap_err(),
        "invalid reference parameter position at program byte 37"
    );
    Ok(())
}

#[test]
fn jumps_and_loans_retain_identity_across_equal_depths() -> anyhow::Result<()> {
    let verifier = WordExecutable::compile(&seed(VERIFIER)?)?;
    let mut branches = snapshot(&[
        (Op::Vector, 0),
        (Op::Constant, 1),
        (Op::Bind, 0),
        (Op::Jump, 4),
        (Op::Leave, 1),
        (Op::Constant, 2),
        (Op::Bind, 0),
        (Op::Leave, 1),
        (Op::Return, 1),
    ]);
    assert!(compare(&verifier, &branches, None).is_ok());
    branches[3 * 3 + 1] = 7;
    assert_eq!(
        compare(&verifier, &branches, None).unwrap_err(),
        "jump into expression or across local scopes at program byte 37"
    );

    // The nested call releases only the second shared loan.
    let mut calls = snapshot(&[
        (Op::Vector, 0),
        (Op::Borrow, 1),
        (Op::Borrow, 1),
        (Op::Call, 12),
        (Op::Length, 1),
        (Op::Call, 8),
        (Op::Push, 1),
        (Op::Return, 1),
        (Op::Function, 3),
        (Op::WordsParam, 0),
        (Op::Get, 2),
        (Op::Ret, 0),
        (Op::Function, 1),
        (Op::WordsParam, 0),
        (Op::RefLength, 0),
        (Op::Ret, 0),
    ]);
    assert!(compare(&verifier, &calls, None).is_ok());
    for (op, message) in [
        (Op::BorrowMut, "conflicting vector borrows"),
        (Op::Pop, "write to borrowed vector"),
    ] {
        calls[3 * 4] = op as u32;
        assert_eq!(
            compare(&verifier, &calls, None).unwrap_err(),
            format!("{message} at program byte 47")
        );
    }
    // An exclusive first argument also excludes reads while evaluating
    // later arguments, even though those reads do not create another loan.
    calls[3] = Op::BorrowMut as u32;
    calls[6] = Op::Length as u32;
    assert_eq!(
        compare(&verifier, &calls, None).unwrap_err(),
        "read of mutably borrowed vector at program byte 27"
    );
    Ok(())
}

#[test]
fn references_cannot_escape_or_be_upgraded_in_a_helper() -> anyhow::Result<()> {
    let verifier = WordExecutable::compile(&seed(VERIFIER)?)?;
    let mut words = snapshot(&[
        (Op::Vector, 0),
        (Op::Return, 1),
        (Op::Function, 1),
        (Op::WordsParam, 0),
        (Op::RefLength, 0),
        (Op::Ret, 0),
    ]);
    for (op, message) in [
        (
            Op::Reborrow,
            "expected a word, found a reference at program byte 57",
        ),
        (
            Op::ReborrowMut,
            "cannot mutably borrow a read-only slice at program byte 47",
        ),
        (
            Op::RefPop,
            "cannot write a read-only slice at program byte 47",
        ),
        (Op::Get, "invalid word slot at program byte 47"),
        (Op::Borrow, "invalid borrow source at program byte 47"),
    ] {
        words[3 * 4] = op as u32;
        assert_eq!(compare(&verifier, &words, None).unwrap_err(), message);
    }
    Ok(())
}

#[test]
fn bounded_mutations_compare_the_first_diagnostic_and_all_effects() -> anyhow::Result<()> {
    let verifier = WordExecutable::compile(&seed(VERIFIER)?)?;
    let original = snapshot(&[
        (Op::Vector, 0),
        (Op::Records, 2),
        (Op::Cpu, 0),
        (Op::Constant, 1),
        (Op::Constant, 4),
        (Op::Histogram, 1),
        (Op::BorrowMut, 1),
        (Op::Call, 11),
        (Op::Constant, 2),
        (Op::Push, 2),
        (Op::Return, 2),
        (Op::Function, 1),
        (Op::VecParam, 0),
        (Op::RefLength, 0),
        (Op::Ret, 0),
    ]);
    assert!(compare(&verifier, &original, None).is_ok());
    let mut words = original.clone();
    // Sweep all opcodes in one entry slot and one helper slot. Also try
    // extreme immediates at every instruction, including call targets.
    for pc in 0..original.len() / 3 {
        if matches!(pc, 5 | 13) {
            for op in 0..=Op::RefPop as u32 + 1 {
                words[3 * pc] = op;
                let _ = compare(&verifier, &words, None);
            }
            words[3 * pc] = original[3 * pc];
        }
        for arg in [0, 1, 2, u32::MAX] {
            words[3 * pc + 1] = arg;
            let _ = compare(&verifier, &words, Some(148));
        }
        words[3 * pc + 1] = original[3 * pc + 1];
    }
    Ok(())
}
