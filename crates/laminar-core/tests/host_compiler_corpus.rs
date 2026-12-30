//! End-to-end checks of the compiler examples with held-out source text.
use laminar_core::lang::host::{HostProgram, WordProgram};

const BOOTSTRAP: &str = include_str!("../../../examples/host/bootstrap.lam");
const MAP: &str = include_str!("../../../examples/host/map_compiler.lam");

fn seed(source: &str) -> anyhow::Result<WordProgram> {
    let parsed = HostProgram::parse(source, "main")?;
    Ok(parsed.integer().unwrap().bytecode().unwrap().clone())
}

fn compile(compiler: &WordProgram, source: &str) -> anyhow::Result<WordProgram> {
    let words = compiler
        .run(source.as_bytes())
        .map_err(anyhow::Error::msg)?;
    WordProgram::decode(&words).map_err(anyhow::Error::msg)
}

#[test]
fn self_hosted_compiler_preserves_identifiers_in_the_same_bucket() -> anyhow::Result<()> {
    let source = "fn main(src: u8[N]) -> Result<u32[_]> {
        let mut out = Vec::new();
        let mut ensure_first = 2;
        let mut ensure_other = 3;
        let mut ensure_third = 4;
        out.push(ensure_first + ensure_other * ensure_third)?;
        out.push(ensure_other + ensure_first * ensure_third)?;
        ensure(out.len() == 2, 9)?;
        Ok(out)
    }";
    let compiler = compile(&seed(BOOTSTRAP)?, BOOTSTRAP)?;
    let program = compile(&compiler, source)?;
    assert_eq!(program, seed(source)?);
    assert_eq!(program.run(b"").unwrap(), [14, 11]);
    Ok(())
}

#[test]
fn incomplete_inputs_report_a_source_position() -> anyhow::Result<()> {
    let compiler = seed(BOOTSTRAP)?;
    let map = compile(&compiler, MAP)?;
    for (program, source) in [
        (
            &compiler,
            "fn main(src:u8[N])->Result<u32[_]>{let mut v=Vec::new();v.push(src[0])?;Ok(v)}",
        ),
        (&map, "map i in 0..N { x[i] + (i * 2) }"),
    ] {
        for end in 0..source.len() {
            let err = program.run(&source.as_bytes()[..end]).unwrap_err();
            assert!(err.contains("failed at source byte"), "{end}: {err}");
        }
    }
    Ok(())
}

#[test]
fn malformed_inputs_stop_at_the_responsible_token() -> anyhow::Result<()> {
    let compiler = seed(BOOTSTRAP)?;
    let map = compile(&compiler, MAP)?;
    let prefix = "fn main(src:u8[N])->Result<u32[_]>{let mut out=Vec::new();";
    for (body, code, token) in [
        ("let mut out = 1;", 105, "out"),
        ("out.push(other)?;", 115, "other"),
        ("out.push(4294967296)?;", 102, "4294967296"),
        ("out.push(1 + )?;", 118, ")"),
        ("out.push(4);", 122, ";"),
    ] {
        let source = format!("{prefix}{body}Ok(out)}}");
        let pos = prefix.len() + body.find(token).unwrap();
        let err = compiler.run(source.as_bytes()).unwrap_err();
        assert!(
            err.contains(&format!("check {code} failed at source byte {pos}")),
            "{source}: {err}"
        );
    }
    for (source, code, token) in [
        ("map i in 0..N { x[i] /* unterminated", 201, "/*"),
        ("map i in 0..N { /*π*/ 4294967296 }", 203, "4294967296"),
        ("map i in 0..N { x[j] }", 204, "j"),
        ("map i in 0..N { x[i+1] }", 207, "+"),
        ("map i in 0..N { (i }", 210, "}"),
    ] {
        let pos = source.find(token).unwrap();
        let err = map.run(source.as_bytes()).unwrap_err();
        assert!(
            err.contains(&format!("check {code} failed at source byte {pos}")),
            "{source}: {err}"
        );
    }
    Ok(())
}

#[test]
fn both_compilers_are_canonical() -> anyhow::Result<()> {
    for source in [BOOTSTRAP, MAP] {
        let actual = HostProgram::parse(source, "main")?.to_string();
        if let Some((n, (a, b))) = actual
            .lines()
            .zip(source.lines())
            .enumerate()
            .find(|(_, (a, b))| a != b)
        {
            anyhow::bail!("line {}: expected {a:?}, found {b:?}", n + 1);
        }
        assert_eq!(source.len(), actual.len());
    }
    Ok(())
}
