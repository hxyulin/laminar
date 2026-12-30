use laminar_core::lang::host::{
    HostProgram,
    IntTensor::{U8, U32},
    IntegerDiagnostic,
};
use laminar_runtime::{KernelCache, MetalRuntime, host::HostExecutable};

const POSTFIX: &str = include_str!("../../../examples/host/postfix.lam");

fn compile(gpu: bool) -> anyhow::Result<HostExecutable> {
    let ctor = if gpu { "Gpu::new(0)" } else { "Cpu::new()" };
    HostExecutable::compile(&HostProgram::parse(
        &POSTFIX.replace("Cpu::new()", ctor),
        "main",
    )?)
}

// A separate evaluator consumes emitted opcodes, without consulting the source.
fn evaluate(code: &[u32]) -> Option<u32> {
    let mut stack = Vec::<u32>::new();
    for &op in code {
        let value = match op {
            0..=9 => op,
            10 => stack.pop()?.checked_add(stack.pop()?)?,
            11 => stack.pop()?.checked_mul(stack.pop()?)?,
            _ => return None,
        };
        stack.push(value);
    }
    (stack.len() == 1).then(|| stack[0])
}

fn corpus(gpu: bool) -> anyhow::Result<()> {
    let exec = compile(gpu)?;
    let run = |src: &str| exec.run_integer(&U8(src.as_bytes().to_vec()), &[]);
    for (src, msg) in [
        ("2 +", "stack underflow at index 1"),
        ("2 3", "invalid final depth (got 2)"),
        ("2 a +", "invalid instruction at index 1"),
        ("   ", "invalid final depth (got 0) at byte 3 (EOF)"),
        ("", "invalid final depth (got 0)"),
        ("* 1 2 +", "stack underflow at index 0"),
        ("2 3 +   * a", "stack underflow at index 3 (byte 8)"),
        (" 1\t", "invalid instruction at index 1"),
    ] {
        let err = run(src).unwrap_err();
        assert!(format!("{err:#}").contains(msg), "{src:?}: {err:#}");
    }
    for (src, code, value) in [
        ("2 3 + 4 *", vec![2, 3, 10, 4, 11], 20),
        ("   0 ", vec![0], 0),
        ("  9 12*+ ", vec![9, 1, 2, 11, 10], 11),
    ] {
        let U32(words) = run(src)? else {
            unreachable!()
        };
        assert_eq!(words, code);
        assert_eq!(evaluate(&words), Some(value));
    }
    let mut long = "1 ".repeat(32770);
    long.push_str(&"+".repeat(32769));
    let U32(words) = run(&long)? else {
        unreachable!()
    };
    assert_eq!(words.len(), 65539);
    assert_eq!(evaluate(&words), Some(32770));
    long.push('!');
    let err = run(&long).unwrap_err();
    let diag = err.downcast_ref::<IntegerDiagnostic>().unwrap();
    assert_eq!(diag.index, Some(65539));
    assert_eq!(diag.source_byte, Some(98309));
    Ok(())
}

#[test]
fn cpu_postfix() -> anyhow::Result<()> {
    corpus(false)
}

#[test]
fn metal_postfix() -> anyhow::Result<()> {
    if !cfg!(feature = "standard") || !MetalRuntime::is_available(&KernelCache::default_dir()?) {
        anyhow::ensure!(
            std::env::var("LAMINAR_REQUIRE_METAL").as_deref() != Ok("1"),
            "Metal required"
        );
        return Ok(());
    }
    corpus(true)
}
