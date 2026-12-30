//! Keep the bytecode VM independent of the runtime's selected CPU backend.
use laminar_core::lang::host::{HostProgram, WordLimits, WordProgram};
use laminar_runtime::host::{CPU_USES_KEEL, WordExecutable};

fn seed(source: &str) -> anyhow::Result<WordProgram> {
    let program = HostProgram::parse(source, "main")?;
    Ok(program.integer().unwrap().bytecode().unwrap().clone())
}

// Check both emitters on the entire corpus, including unreachable functions,
// storage traps and the instruction just before a budget is exhausted.
fn compile_cpu(program: &WordProgram) -> anyhow::Result<WordExecutable> {
    if CPU_USES_KEEL {
        let lowerer = seed(include_str!("../../../host/compiler/keel.lam"))?;
        WordExecutable::compile_with(program, &WordExecutable::compile(&lowerer)?)
    } else {
        WordExecutable::compile(program)
    }
}

struct Pair {
    vm: WordProgram,
    cpu: WordExecutable,
}

impl Pair {
    fn compile(source: &str) -> anyhow::Result<Self> {
        let vm = seed(source)?;
        let cpu = compile_cpu(&vm)?;
        Ok(Self { vm, cpu })
    }

    fn check(&self, input: &[u8], limits: WordLimits) -> Result<Vec<u32>, String> {
        let expected = self.vm.run_with_limits(input, limits);
        let result = self.cpu.run_with_limits(input, limits);
        assert_eq!(result, expected, "{input:?} with {limits:?}");
        result
    }

    fn run(&self, input: &[u8]) -> Result<Vec<u32>, String> {
        self.check(input, WordLimits::default())
    }
}

#[test]
fn unsigned_results_and_checked_operations_survive_reuse() -> anyhow::Result<()> {
    let source = "fn main(src:u8[N])->Result<u32[_]>{
        let mut out=Vec::new();
        let a=4294967295-src[0];
        let b=src[1];
        out.push(a>b)?;
        out.push(a>=4294967295)?;
        out.push(a<4294967295)?;
        out.push(a<=b)?;
        out.push(a==b)?;
        out.push(a!=b)?;
        out.push(calc(src[2],a,b))?;
        Ok(out)
    }
    fn calc(op:u32,a:u32,b:u32)->u32{
        if op==0{return a+b;}
        if op==1{return b-a;}
        if op==2{return a*b;}
        if op==3{return a/b;}
        return a%b;
    }";
    let pair = Pair::compile(source)?;
    for (op, sign, rhs, message) in [
        (0, "+", 1, "integer overflow"),
        (1, "-", 0, "integer overflow"),
        (2, "*", 2, "integer overflow"),
        (3, "/", 0, "division by zero"),
        (4, "%", 0, "division by zero"),
    ] {
        let byte = source.rfind(sign).unwrap();
        assert_eq!(
            pair.run(&[0, rhs, op]).unwrap_err(),
            format!("{message} at program byte {byte}")
        );
    }
    assert_eq!(pair.run(&[0, 1, 2]).unwrap(), [1, 1, 0, 0, 0, 1, u32::MAX]);
    assert_eq!(
        pair.run(&[1, 2, 3]).unwrap(),
        [1, 0, 1, 0, 0, 1, 2_147_483_647]
    );
    assert_eq!(pair.run(&[0, 2, 4]).unwrap()[6], 1);
    Ok(())
}

#[test]
fn every_step_budget_stops_at_the_same_source_byte() -> anyhow::Result<()> {
    let pair = Pair::compile(
        "fn main(src:u8[N])->Result<u32[_]>{
        let mut out=Vec::new();
        let mut i=0;
        let base=10;
        while i<src.len(){
            let n=src[i];
            if n==0{
                let base=20;
                out.push(base)?;
            }else{
                out.push(base+f(&src,i))?;
            }
            i=i+1;
        }
        Ok(out)
    }
    fn f(data:&[u8],i:u32)->u32{
        let mut n=data[i];
        ensure(n<100,77,i)?;
        n=n+1;
        return n;
    }",
    )?;
    // Exercise both successors, the back edge, the reference parameter
    // declaration, a return into a pending expression, and an early failure.
    for input in [[0, 4], [0, 100]] {
        let final_result = pair.vm.run(&input);
        let mut reached_end = false;
        for steps in 0..128 {
            let result = pair.check(&input, WordLimits { steps, words: 2 });
            if result == final_result {
                reached_end = true;
                break;
            }
            assert!(
                result
                    .unwrap_err()
                    .starts_with("instruction budget exhausted")
            );
        }
        assert!(reached_end);
    }
    assert!(
        pair.run(&[0, 100])
            .unwrap_err()
            .contains("check 77 failed at source byte 1")
    );
    assert_eq!(pair.run(&[0, 4]).unwrap(), [20, 15]);
    Ok(())
}

#[test]
fn recursive_call_limit_and_caller_operands() -> anyhow::Result<()> {
    let source = "fn main(src:u8[N])->Result<u32[_]>{
        let mut out=Vec::new();
        out.push(100+depth(1023+src[0]))?;
        Ok(out)
    }
    fn depth(n:u32)->u32{
        if n==0{return 1;}
        return 1+depth(n-1);
    }";
    let pair = Pair::compile(source)?;
    let byte = source.find("depth(n-1)").unwrap();
    assert_eq!(
        pair.run(&[1]).unwrap_err(),
        format!("call depth exceeds 1024 at program byte {byte}")
    );
    assert_eq!(pair.run(&[0]).unwrap(), [1124]);
    Ok(())
}

#[test]
fn records_and_mutable_reborrows_share_one_live_word_budget() -> anyhow::Result<()> {
    let pair = Pair::compile(
        "struct Pair{a:u32,b:u32}
    fn main(src:u8[N])->Result<u32[_]>{
        let mut rows=Vec::<Pair>::new();
        let mut tmp=Vec::new();
        rows.push(Pair{a:3,b:5})?;
        let value=rows[0].b+forward(&mut tmp,src[0]);
        rows.truncate(src[1])?;
        rows.push(Pair{a:value,b:tmp[src[2]]})?;
        Ok(rows.into_words())
    }
    fn forward(v:&mut Vec<u32>,i:u32)->u32{
        v.push(6)?;
        v.push(7)?;
        return shrink(&mut v,i);
    }
    fn shrink(dst:&mut Vec<u32>,i:u32)->u32{
        dst[i]=dst[0]+2;
        dst.truncate(i+1)?;
        return dst.pop()?;
    }",
    )?;
    let input = [1, 0, 0];
    for words in 0..4 {
        let error = pair
            .check(&input, WordLimits { steps: 200, words })
            .unwrap_err();
        assert!(error.contains("arena capacity"));
    }
    for bad in [&[][..], &[2, 0, 0], &[1, 2, 0], &[1, 0, 1]] {
        assert!(pair.run(bad).is_err());
    }
    assert_eq!(
        pair.check(
            &input,
            WordLimits {
                steps: 200,
                words: 4
            }
        )
        .unwrap(),
        [13, 6]
    );
    assert_eq!(pair.run(&[1, 1, 0]).unwrap(), [3, 5, 13, 6]);
    Ok(())
}

#[test]
fn cpu_library_replacements_check_inputs_and_output_capacity() -> anyhow::Result<()> {
    let pair = Pair::compile(
        "fn main(src:u8[N])->Result<u32[_]>{
        let mut values=Vec::new();
        let mut aux=Vec::new();
        let mut i=1;
        let cpu=Cpu::new()?;
        while i<src.len(){
            values.push(i)?;
            aux.push(src[i])?;
            i=i+1;
        }
        if src[0]==0{aux=cpu.histogram(&aux,4)?;}
        if src[0]==1{aux=cpu.scatter(&values,&aux)?;}
        if src[0]==2{aux=cpu.segmented_inclusive_scan(&values,&aux)?;}
        if src[0]==3{aux=cpu.segmented_exclusive_scan(&values,&aux)?;}
        if src[0]==4{aux=cpu.unique(&aux)?;aux=cpu.radix_sort(&aux)?;}
        Ok(aux)
    }",
    )?;
    for bad in [[0, 0, 4, 1], [1, 1, 1, 0], [2, 0, 2, 0], [3, 0, 0, 3]] {
        assert!(pair.run(&bad).is_err());
    }
    let histogram = [0, 2, 2, 0];
    assert!(
        pair.check(
            &histogram,
            WordLimits {
                steps: 500,
                words: 6
            }
        )
        .unwrap_err()
        .contains("library result exceeds arena capacity")
    );
    assert_eq!(pair.run(&histogram).unwrap(), [1, 0, 2, 0]);
    assert_eq!(pair.run(&[1, 2, 0, 1]).unwrap(), [2, 3, 1]);
    assert_eq!(pair.run(&[2, 0, 0, 1]).unwrap(), [1, 3, 3]);
    assert_eq!(pair.run(&[3, 0, 0, 1]).unwrap(), [0, 1, 0]);
    assert_eq!(pair.run(&[4, 9, 0, 9]).unwrap(), [0, 9]);
    Ok(())
}

fn compare_triples(actual: &[u32], expected: &[u32]) {
    assert_eq!(actual.len(), expected.len());
    let (actual, tail) = actual.as_chunks::<3>();
    assert_eq!(tail.len(), 0);
    for (pc, (a, b)) in actual.iter().zip(expected.as_chunks::<3>().0).enumerate() {
        assert_eq!(a, b, "instruction {pc}");
    }
}

#[test]
fn saved_compiler_rebuilds_exact_triples_and_reports_bad_source() -> anyhow::Result<()> {
    assert_eq!(
        WordExecutable::BACKEND,
        if CPU_USES_KEEL {
            "cpu-keel-jit"
        } else {
            "cpu-word-vm"
        }
    );
    let source = include_str!("../../../examples/host/bootstrap.lam");
    let words = seed(source)?.words();
    let saved = WordProgram::decode(&words).map_err(anyhow::Error::msg)?;
    let cpu = WordExecutable::compile(&saved)?;
    let bad = b"fn main(src:u8[N])->Result<u32[_]>{let broken=";
    let error = saved.run(bad).unwrap_err();
    assert_eq!(cpu.run(bad).unwrap_err(), error);
    let rebuilt = cpu.run(source.as_bytes()).map_err(anyhow::Error::msg)?;
    compare_triples(&rebuilt, &words);
    let held_out = include_str!("../../../examples/host/token_spans.lam");
    let compiled = cpu
        .compile_host(held_out.as_bytes())
        .map_err(anyhow::Error::msg)?;
    compare_triples(&compiled.words(), &seed(held_out)?.words());
    let scanner = WordExecutable::compile(&compiled)?;
    assert_eq!(scanner.run(b"12 +").unwrap(), [0, 0, 2, 1, 3, 1]);
    Ok(())
}

#[test]
fn unused_helper_arity_cannot_size_the_native_frame() -> anyhow::Result<()> {
    use laminar_core::lang::host::WordOp as Op;
    let words = [
        [Op::Vector as u32, 0, 0],
        [Op::Return as u32, 1, 1],
        [Op::Function as u32, u32::MAX, 2],
        [Op::Get as u32, u32::MAX - 1, 3],
        [Op::Ret as u32, 0, 4],
    ];
    let vm = WordProgram::decode(words.as_flattened()).map_err(anyhow::Error::msg)?;
    let cpu = compile_cpu(&vm)?;
    if CPU_USES_KEEL {
        let text = WordExecutable::emit_keel(&vm)?;
        assert!(!text.contains("@lam_word_3"));
    }
    assert_eq!(Pair { vm, cpu }.run(&[]).unwrap(), [] as [u32; 0]);
    Ok(())
}
