use laminar_core::lang::host::{HostProgram, WordLimits, WordProgram};

const COMPILER: &str = include_str!("../../../examples/host/bootstrap.lam");
fn compile(source: &str) -> anyhow::Result<WordProgram> {
    Ok(HostProgram::parse(source, "main")?
        .integer()
        .unwrap()
        .bytecode()
        .unwrap()
        .clone())
}
fn compare(seed: &WordProgram, next: &WordProgram) {
    let a = seed.words();
    let b = next.words();
    if let Some(i) = a.iter().zip(&b).position(|(x, y)| x != y) {
        let index = i / 3;
        panic!(
            "instruction {index}: seed {:?}, next {:?}",
            &a[index * 3..index * 3 + 3],
            &b[index * 3..index * 3 + 3]
        );
    }
    assert_eq!(a.len(), b.len());
}

#[test]
fn self_compilation() -> anyhow::Result<()> {
    let seed = compile(COMPILER)?;
    let build = |compiler: &WordProgram, source: &str| -> anyhow::Result<_> {
        compiler
            .compile_host(source.as_bytes())
            .map_err(anyhow::Error::msg)
    };
    let stage_two = build(&seed, COMPILER)?;
    compare(&seed, &stage_two);
    let stage_three = build(&stage_two, COMPILER)?;
    compare(&stage_two, &stage_three);
    let held_out = "fn main(src: u8[N]) -> Result<u32[_]> {
        let mut out = Vec::new();
        let mut n = 0;
        while n < src.len() {
            if src[n] != 32 { out.push(src[n] * 2 + n)?; } else {out.push(0)?;}
            n = n + 1;
        }
        ensure(out.len() >= 2, 7, n)?;
        out[0] = (out[0] + 1) % 100;
        Ok(out)
    }";
    let reference = compile(held_out)?;
    for compiler in [&stage_two, &stage_three] {
        let compiled = build(compiler, held_out)?;
        compare(&reference, &compiled);
        assert_eq!(compiled.run(b"A z").unwrap(), [31, 0, 246]);
        assert!(
            compiled
                .run(b"x")
                .unwrap_err()
                .contains("check 7 failed at source byte 1")
        );
    }
    Ok(())
}

#[test]
fn rejected_bytecode_and_bounded_execution() -> anyhow::Result<()> {
    for bad in [
        &[][..],
        &[1],
        &[42, 0, 0],
        &[24, 0, 0],
        &[1, 0, 0, 24, 1, 0],
        &[2, 0, 0, 7, 1, 0, 24, 1, 0],
        &[2, 0, 0, 22, 0, 0, 24, 1, 0],
        &[2, 0, 0, 22, 3, 0, 3, 1, 0, 9, 1, 0, 24, 1, 0],
    ] {
        assert!(WordProgram::decode(bad).is_err(), "{bad:?}");
    }
    let code = compile(
        "fn main(src:u8[N])->Result<u32[_]>{let mut out=Vec::new();while 1 {out.push(1)?;} Ok(out)}",
    )?;
    let run = |steps, words| {
        code.run_with_limits(&[], WordLimits { steps, words })
            .unwrap_err()
    };
    assert!(run(100, 2).contains("need at least 3"));
    assert!(run(5, 100).contains("instruction budget exhausted"));
    // Even valid instructions must point into the source being compiled.
    let misplaced = compile(
        "fn main(src:u8[N])->Result<u32[_]>{let mut v=Vec::new();v.push(2)?;v.push(0)?;v.push(0)?;v.push(24)?;v.push(1)?;v.push(1)?;Ok(v)}",
    )?;
    assert!(
        misplaced
            .compile_host(b"x")
            .unwrap_err()
            .contains("host location out of range")
    );
    assert!(misplaced.compile_host(b"xy").is_ok());
    Ok(())
}

const MAP: &str = include_str!("../../../examples/host/map_compiler.lam");
const SPANS: &str = include_str!("../../../examples/host/token_spans.lam");

#[test]
fn typed_record_layout_and_atomic_reservation() -> anyhow::Result<()> {
    let p = HostProgram::parse(SPANS, "main")?;
    assert_eq!(p.to_string(), SPANS);
    let code = p.integer().unwrap().bytecode().unwrap();
    assert_eq!(
        code.run(b" 12+3 *").unwrap(),
        [0, 1, 2, 1, 3, 1, 0, 4, 1, 2, 6, 1]
    );
    assert_eq!(code.run(b"").unwrap(), Vec::<u32>::new());
    assert!(code.run(b" 12$").unwrap_err().contains("source byte 3"));
    let limit = WordLimits {
        steps: 10_000,
        words: 5,
    };
    assert!(
        code.run_with_limits(b"1+", limit)
            .unwrap_err()
            .contains("need at least 6")
    );
    let read = SPANS.replace(
        "Ok(tokens.into_words())",
        "ensure(tokens.len() == 2, 2)?; ensure(tokens[1].start == 4, 3)?; Ok(tokens.into_words())",
    );
    assert!(compile(&read)?.run(b"123 +").is_ok());
    for (from, to) in [
        ("Kind::Star", "Kind::Unknown"),
        ("len: u32", "start: u32"),
        ("kind: Kind", "kind: Missing"),
        ("len: 1", "len: 1, start: 2"),
        ("tokens.into_words()", "tokens"),
    ] {
        assert!(
            HostProgram::parse(&SPANS.replace(from, to), "main").is_err(),
            "{from}"
        );
    }
    Ok(())
}

#[test]
fn compiled_map_matches_reference_including_byte_positions() -> anyhow::Result<()> {
    use laminar_core::lang::host::{Cpu, WordMap};
    let seed = compile(COMPILER)?;
    let compiler = seed.compile_host(COMPILER.as_bytes()).unwrap();
    let map = compiler.compile_host(MAP.as_bytes()).unwrap();
    compare(&compile(MAP)?, &map);
    let src = b"map i in 0..N { x[i] * 3 + i }";
    assert_eq!(
        map.run(src).unwrap(),
        [4, 0, 16, 3, 3, 23, 12, 0, 21, 4, 1, 27, 10, 0, 25]
    );
    let cpu = Cpu::with_threads(4).unwrap();
    let x: Vec<_> = (0..65539u32).map(|i| i % 101).collect();
    let code = map.compile_map(src).unwrap();
    assert_eq!(
        code.run(&cpu, &x).unwrap(),
        x.iter()
            .zip(0u32..)
            .map(|(&v, i)| v * 3 + i)
            .collect::<Vec<_>>()
    );
    assert_eq!(code.run(&cpu, &[]).unwrap(), Vec::<u32>::new());
    let source = "map i in 0..N { /* π /* nested */ */ x[i] / (i - 1) }";
    let bad = map.compile_map(source.as_bytes()).unwrap();
    let failure = bad.run(&cpu, &x).unwrap_err();
    assert_eq!(
        failure,
        format!(
            "integer overflow at program byte {}, lane 0",
            source.find('-').unwrap()
        )
    );
    for bad in [
        &[][..],
        &[3, 1],
        &[4, 2, 0],
        &[4, 0, 1],
        &[3, 0, 0, 3, 1, 0],
        &[10, 0, 0],
        &[22, 0, 0],
    ] {
        assert!(WordMap::decode(bad, 1).is_err());
    }
    Ok(())
}

#[test]
fn explicit_cpu_collection_calls() -> anyhow::Result<()> {
    let source = include_str!("../../../examples/host/vocabulary.lam");
    let program = HostProgram::parse(source, "main")?;
    assert_eq!(program.to_string(), source);
    assert_eq!(compile(source)?.run(b"zabba").unwrap(), [97, 98, 122]);
    let calls = "keys = cpu.unique(&keys)?;\n    keys = cpu.radix_sort(&keys)?;";
    let histogram = compile(&source.replace(calls, "keys = cpu.histogram(&keys, 3)?;"))?;
    assert_eq!(histogram.run(&[1, 1, 2]).unwrap(), [0, 2, 1]);
    let err = histogram
        .run_with_limits(
            &[],
            WordLimits {
                words: 2,
                steps: 50,
            },
        )
        .unwrap_err();
    assert!(err.contains("exceeds arena capacity"));
    for (op, want) in [
        ("scatter", vec![3, 2, 1]),
        ("segmented_inclusive_scan", vec![1, 2, 5]),
        ("segmented_exclusive_scan", vec![0, 0, 2]),
    ] {
        let aux = if op == "scatter" { "2 - i" } else { "i == 1" };
        let src = source
            .replace("let cpu", "let mut aux=Vec::new();let cpu")
            .replace("keys.push", &format!("aux.push({aux})?;keys.push"))
            .replace(calls, &format!("keys = cpu.{op}(&keys,&aux)?;"));
        assert_eq!(compile(&src)?.run(&[1, 2, 3]).unwrap(), want);
    }
    assert!(compile(&source.replace("let cpu = Cpu::new()?;", "")).is_err());
    Ok(())
}
