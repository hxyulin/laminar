//! Differential tests for functions in the self-hosted sequential language.
use laminar_core::lang::host::{HostProgram, WordProgram};

const COMPILER: &str = include_str!("../../../examples/host/bootstrap.lam");
const ENTRY: &str = "fn main(src:u8[N])->Result<u32[_]>{let mut out=Vec::new();";

fn seed(source: &str) -> anyhow::Result<WordProgram> {
    let parsed = HostProgram::parse(source, "main")?;
    Ok(parsed.integer().unwrap().bytecode().unwrap().clone())
}

fn rebuild() -> anyhow::Result<WordProgram> {
    let first = seed(COMPILER)?;
    let second = first
        .compile_host(COMPILER.as_bytes())
        .map_err(anyhow::Error::msg)?;
    assert_eq!(first, second);
    Ok(second)
}

fn compare(source: &str) -> anyhow::Result<WordProgram> {
    let compiler = rebuild()?;
    let formatted = HostProgram::parse(source, "main")?.to_string();
    assert_eq!(
        HostProgram::parse(&formatted, "main")?.to_string(),
        formatted
    );
    let compile = |text: &str| -> anyhow::Result<WordProgram> {
        let code = compiler
            .compile_host(text.as_bytes())
            .map_err(anyhow::Error::msg)?;
        // Compare the full triples, including call targets and byte offsets.
        assert_eq!(code, seed(text)?);
        Ok(code)
    };
    compile(&formatted)?;
    compile(source)
}

#[test]
fn forward_calls_preserve_argument_order_and_recursive_frames() -> anyhow::Result<()> {
    let source = format!(
        "{ENTRY}
         out.push(100 + pair(fib(src[0]), pair(unit(), 2)))?;
         out.push(odd(src[0]))?;
         Ok(out)
         }}
         fn odd(n:u32)->u32 {{
             if n == 0 {{ return 0; }}
             return even(n - 1);
         }}
         fn fib(n:u32)->u32 {{
             if n < 2 {{ return n; }}
             let left = fib(n - 1);
             return left + fib(n - 2);
         }}
         fn even(n:u32)->u32 {{
             if n == 0 {{ return 1; }}
             return odd(n - 1);
         }}
         fn pair(a:u32,b:u32)->u32 {{return a * 10 + b;}}
         fn unit()->u32 {{return 1;}}"
    );
    let program = compare(&source)?;
    assert_eq!(program.run(&[7]).unwrap(), [242, 1]);
    assert_eq!(program.run(&[0]).unwrap(), [112, 0]);
    Ok(())
}

#[test]
fn loop_and_branch_bindings_end_at_the_closing_brace() -> anyhow::Result<()> {
    let source = format!(
        "{ENTRY}
         let mut i = 0;
         let base = src.len();
         while i < base {{
             let item = src[i];
             if item == 0 {{
                 let base = item + 1;
                 out.push(base)?;
             }} else {{
                 let base = sum(item);
                 out.push(base)?;
             }}
             i = i + 1;
         }}
         out.push(base)?;
         Ok(out)
         }}
         fn sum(n:u32)->u32 {{
             let mut total = 0;
             let mut i = n;
             while i > 0 {{
                 let n = i;
                 total = total + n;
                 if total > 10 {{ return 10; }}
                 i = i - 1;
             }}
             return total;
         }}"
    );
    let program = compare(&source)?;
    assert_eq!(program.run(&[0, 2, 5, 1]).unwrap(), [1, 3, 10, 1, 4]);
    assert_eq!(program.run(&[]).unwrap(), [0]);
    Ok(())
}

#[test]
fn helper_fault_points_to_the_operator_and_does_not_poison_reuse() -> anyhow::Result<()> {
    let source = format!(
        "{ENTRY}out.push(1)?;out.push(divide(24,src[0]))?;Ok(out)}}
         fn divide(value:u32,d:u32)->u32{{return value / d;}}"
    );
    let program = compare(&source)?;
    assert_eq!(
        program.run(&[0]).unwrap_err(),
        format!(
            "division by zero at program byte {}",
            source.find('/').unwrap()
        )
    );
    assert_eq!(program.run(&[3]).unwrap(), [1, 8]);
    Ok(())
}

#[test]
fn both_compilers_reject_invalid_calls_bindings_and_returns() -> anyhow::Result<()> {
    let compiler = rebuild()?;
    for (body, helper) in [
        ("out.push(missing())?;", ""),
        ("out.push(f())?;", "fn f(a:u32)->u32{return a;}"),
        ("out.push(f(1,2))?;", "fn f(a:u32)->u32{return a;}"),
        ("out.push(f(out))?;", "fn f(a:u32)->u32{return a;}"),
        ("let k=1;k=2;", ""),
        ("let k=1;let k=2;", ""),
        ("if 1 {let k=1;} out.push(k)?;", ""),
        ("return 3;", ""),
        ("", "fn f()->u32{return 1;} fn f()->u32{return 2;}"),
        ("", "fn f(a:u32,a:u32)->u32{return a;}"),
        ("", "fn f(a:u32)->u32{a=1;return a;}"),
        ("", "fn f(a:u32)->u32{let a=1;return a;}"),
        ("", "fn f()->u32{return out.len();}"),
        ("", "fn f()->u32{return src[0];}"),
        ("", "fn f()->u32{if 1 {return 1;}}"),
        ("", "fn f()->u32{return ;}"),
        ("", "fn f()->u32{return 1}"),
        ("", "fn f(a:u8)->u32{return a;}"),
    ] {
        let source = format!("{ENTRY}{body}Ok(out)}}{helper}");
        assert!(
            HostProgram::parse(&source, "main").is_err(),
            "seed accepted {source}"
        );
        let err = compiler.run(source.as_bytes()).expect_err(&source);
        assert!(err.contains("failed at source byte"), "{source}: {err}");
    }
    Ok(())
}

#[test]
fn truncated_calls_and_function_headers_have_source_diagnostics() -> anyhow::Result<()> {
    let compiler = rebuild()?;
    let source = format!("{ENTRY}out.push(f(1,2))?;Ok(out)}}fn f(a:u32,b:u32)->u32{{return a+b;}}");
    for end in ENTRY.len()..source.len() {
        let prefix = &source[..end];
        assert!(HostProgram::parse(prefix, "main").is_err(), "{prefix}");
        let err = compiler.run(prefix.as_bytes()).expect_err(prefix);
        assert!(err.contains("failed at source byte"), "{prefix}: {err}");
    }
    Ok(())
}
