//! Portable layouts must survive the transition from the Rust seed to Laminar.
use laminar_core::lang::host::{HostProgram, WordLimits, WordProgram};

const COMPILER: &str = include_str!("../../../examples/host/bootstrap.lam");
const TOKENS: &str = include_str!("../../../examples/host/token_spans.lam");
const SMALL: &str = "enum Tag { A, B }
struct Item { tag: Tag, len: u32 }
fn main(src:u8[N])->Result<u32[_]>{
    let mut items=Vec::<Item>::new();
    items.push(Item {tag:Tag::B,len:src[0]})?;
    ensure(items[0].len==src[0],7)?;
    Ok(items.into_words())
}";

fn seed(source: &str) -> anyhow::Result<WordProgram> {
    let host = HostProgram::parse(source, "main")?;
    Ok(host.integer().unwrap().bytecode().unwrap().clone())
}

fn rebuild() -> anyhow::Result<WordProgram> {
    let first = seed(COMPILER)?;
    let second = first
        .compile_host(COMPILER.as_bytes())
        .map_err(anyhow::Error::msg)?;
    assert_eq!(first, second);
    Ok(second)
}

fn compare(compiler: &WordProgram, source: &str) -> anyhow::Result<WordProgram> {
    let reference = seed(source)?;
    let program = compiler
        .compile_host(source.as_bytes())
        .map_err(anyhow::Error::msg)?;
    // Include field offsets, declaration widths and the byte of each operation.
    assert_eq!(program.words(), reference.words());
    Ok(program)
}

#[test]
fn rebuilt_compiler_emits_the_token_scanner() -> anyhow::Result<()> {
    let compiler = rebuild()?;
    let program = compare(&compiler, TOKENS)?;
    assert_eq!(
        program.run(b" 12+3 *").unwrap(),
        [0, 1, 2, 1, 3, 1, 0, 4, 1, 2, 6, 1]
    );
    assert_eq!(program.run(b"").unwrap(), Vec::<u32>::new());
    let error = program.run(b" 12$").unwrap_err();
    assert_eq!(error, seed(TOKENS)?.run(b" 12$").unwrap_err());
    assert!(error.contains("source byte 3"));
    Ok(())
}

#[test]
fn independent_layouts_keep_names_tags_and_nested_field_indices() -> anyhow::Result<()> {
    let source = "enum Kind { Add, Read, }
enum Mode { Read, Add }
struct Item { kind: Kind, len: u32, index: u32, }
struct Summary { kind: Mode, item: u32 }
fn main(src:u8[N])->Result<u32[_]>{
    let mut item=Vec::<Item>::new();
    let mut summary=Vec::<Summary>::new();
    let mut index=0;
    item.push(Item{kind:Kind::Read, len:src.len(), index:1,})?;
    item.push(Item{kind:Kind::Add, len:mix(item[0].len,src[0]), index:item.len()-1})?;
    index=item[item[0].index].index;
    summary.push(Summary{kind:Mode::Read,item:item[index].kind})?;
    summary.push(Summary{kind:Mode::Add,item:mix(item[item[index].index].len,summary[0].item)})?;
    ensure(summary.len()==2,1)?;
    Ok(summary.into_words())
}
fn mix(item:u32,index:u32)->u32{return item*10+index;}";
    let compiler = rebuild()?;
    let formatted = HostProgram::parse(source, "main")?.to_string();
    for text in [source, &formatted] {
        let program = compare(&compiler, text)?;
        assert_eq!(program.run(&[3, 9]).unwrap(), [0, 1, 1, 231]);
    }
    Ok(())
}

#[test]
fn qualified_tags_use_the_type_namespace_in_expressions() -> anyhow::Result<()> {
    let source = "enum Tag { First, Second }
enum Other { Second, First }
fn main(src:u8[N])->Result<u32[_]>{
    let mut out=Vec::new();
    let Tag=40;
    out.push(Tag+Tag::Second+check(Other::Second))?;
    Ok(out)
}
fn check(Tag:u32)->u32{return Tag==Tag::First;}";
    let compiler = rebuild()?;
    let formatted = HostProgram::parse(source, "main")?.to_string();
    for text in [source, &formatted] {
        let program = compare(&compiler, text)?;
        assert_eq!(program.run(&[]).unwrap(), [42]);
    }
    for bad in ["Tag::Missing", "Unknown::First", "Tag::", "Tag:First"] {
        let malformed = source.replace("Tag::Second", bad);
        assert!(HostProgram::parse(&malformed, "main").is_err());
        let error = compiler.run(malformed.as_bytes()).expect_err(bad);
        assert!(error.contains("failed at source byte"), "{bad}: {error}");
    }
    Ok(())
}

#[test]
fn record_push_reserves_the_complete_width_and_reuses_cleanly() -> anyhow::Result<()> {
    let compiler = rebuild()?;
    let program = compare(&compiler, SMALL)?;
    let run = |words| program.run_with_limits(&[42], WordLimits { steps: 1000, words });
    let error = run(1).unwrap_err();
    assert!(error.contains("need at least 2"), "{error}");
    assert!(error.ends_with(&format!(
        "program byte {}",
        SMALL.find("items.push").unwrap()
    )));
    assert_eq!(run(2).unwrap(), [1, 42]);

    let out_of_bounds = SMALL.replace("items[0]", "items[1]");
    let error = compare(&compiler, &out_of_bounds)?.run(&[0]).unwrap_err();
    assert!(error.contains("out of bounds"), "{error}");
    assert!(error.ends_with(&format!(
        "program byte {}",
        out_of_bounds.find("items[1]").unwrap()
    )));
    Ok(())
}

#[test]
fn both_frontends_reject_malformed_layouts_and_constructors() -> anyhow::Result<()> {
    let compiler = rebuild()?;
    for (from, to) in [
        ("A, B", ""),
        ("A, B", "A, A"),
        ("tag: Tag, len: u32", ""),
        ("len: u32", "tag: u32"),
        ("len: u32", "len: Missing"),
        ("len: u32", "len: Item"),
        ("struct Item", "struct Tag"),
        ("struct Item", "enum Tag { C } struct Item"),
        ("Vec::<Item>", "Vec::<Unknown>"),
        ("Vec::<Item>", "Vec::<Tag>"),
        ("Item {tag:", "Unknown {tag:"),
        ("tag:Tag::B,len:src[0]", "len:src[0],tag:Tag::B"),
        ("tag:Tag::B,", ""),
        (",len:src[0]", ""),
        ("len:src[0]", "len:src[0],len:0"),
        ("Tag::B", "Tag::C"),
        ("Tag::B", "Other::B"),
        (
            "struct Item { tag: Tag",
            "enum Other { A, B } struct Item { tag: Other",
        ),
        ("tag: Tag, len: u32", "tag: u32, len: Tag"),
        ("Tag::B", "1"),
        ("items[0].len", "items[0].missing"),
        ("items[0].len", "items[0]"),
        ("items[0].len", "items[0].len()"),
        ("ensure(", "items[0]=1;ensure("),
        ("items.into_words()", "items"),
    ] {
        let source = SMALL.replace(from, to);
        assert!(
            HostProgram::parse(&source, "main").is_err(),
            "seed accepted {source}"
        );
        let error = compiler.run(source.as_bytes()).expect_err(&source);
        assert!(error.contains("failed at source byte"), "{source}: {error}");
    }
    Ok(())
}

#[test]
fn truncated_record_syntax_reports_source_bytes() -> anyhow::Result<()> {
    let compiler = rebuild()?;
    for end in 0..SMALL.len() {
        let source = &SMALL[..end];
        assert!(HostProgram::parse(source, "main").is_err(), "{source}");
        let error = compiler.run(source.as_bytes()).expect_err(source);
        assert!(error.contains("failed at source byte"), "{end}: {error}");
    }
    Ok(())
}
