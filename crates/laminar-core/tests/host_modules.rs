//! Module scope, qualified calls and source positions across a compiler rebuild.
use laminar_core::lang::host::{HostProgram, WordProgram};

const COMPILER: &str = include_str!("../../../examples/host/bootstrap.lam");
const ENTRY: &str = "fn main(src:u8[N])->Result<u32[_]>{let mut out=Vec::new();";
const BYTES: &str = include_str!("../../../host/stdlib/bytes.lam");
const WORDS: &str = include_str!("../../../host/stdlib/words.lam");
const LOCATIONS: &str = include_str!("../../../host/examples/locations.lam");

fn seed(source: &str) -> anyhow::Result<WordProgram> {
    let host = HostProgram::parse(source, "main")?;
    Ok(host.integer().unwrap().bytecode().unwrap().clone())
}

fn rebuild() -> anyhow::Result<WordProgram> {
    let saved = WordProgram::decode(&seed(COMPILER)?.words()).map_err(anyhow::Error::msg)?;
    let compiler = saved
        .compile_host(COMPILER.as_bytes())
        .map_err(anyhow::Error::msg)?;
    assert!(compiler == saved, "compiler changed on rebuild");
    Ok(compiler)
}

fn compare(source: &str) -> anyhow::Result<WordProgram> {
    let compiler = rebuild()?;
    let canonical = HostProgram::parse(source, "main")?.to_string();
    assert_eq!(
        HostProgram::parse(&canonical, "main")?.to_string(),
        canonical
    );
    let compile = |text: &str| -> anyhow::Result<WordProgram> {
        let program = compiler
            .compile_host(text.as_bytes())
            .map_err(anyhow::Error::msg)?;
        assert!(program == seed(text)?, "different instructions for {text}");
        Ok(program)
    };
    compile(&canonical)?;
    compile(source)
}

fn reject(compiler: &WordProgram, source: &str) -> usize {
    assert!(
        HostProgram::parse(source, "main").is_err(),
        "seed accepted {source}"
    );
    let error = compiler.run(source.as_bytes()).expect_err(source);
    let byte = error
        .split_once("failed at source byte ")
        .and_then(|(_, rest)| rest.split_whitespace().next())
        .and_then(|n| n.parse::<usize>().ok())
        .unwrap_or_else(|| panic!("{source}: {error}"));
    assert!(byte <= source.len(), "{source}: {error}");
    byte
}

#[test]
fn standard_library_maps_byte_positions_to_lines() -> anyhow::Result<()> {
    let source = format!("{LOCATIONS}\n{BYTES}\n{WORDS}");
    assert_eq!(HostProgram::parse(&source, "main")?.to_string(), source);
    let program = compare(&source)?;
    for text in ["", "@", "a\n", "@ab\nπ@", "\r\n@@\n\n@\n", "a@b@c@"] {
        let mut expected = Vec::new();
        for (line, content) in text.split('\n').enumerate() {
            for (column, _) in content.match_indices('@') {
                expected.extend([line as u32 + 1, column as u32 + 1]);
            }
        }
        assert_eq!(program.run(text.as_bytes()).unwrap(), expected, "{text:?}");
    }
    // Each call replaces the previous index, including a final empty line.
    let index = compare(&format!(
        "{ENTRY}out.push(99)?;bytes::line_starts(&src,&mut out);Ok(out)}}\n{BYTES}"
    ))?;
    assert_eq!(index.run(b"\n\n").unwrap(), [0, 1, 2]);
    assert_eq!(index.run(b"").unwrap(), [0]);
    let find = compare(&format!(
        "{ENTRY}out.push(bytes::find(&src,src[0],src[1]*2))?;Ok(out)}}\n{BYTES}"
    ))?;
    assert_eq!(find.run(&[2, 1, 2]).unwrap(), [2]);
    assert_eq!(find.run(&[2, 1]).unwrap(), [2]);
    assert!(
        find.run(&[3, 1])
            .unwrap_err()
            .contains("check 301 failed at source byte 3")
    );
    assert!(
        find.run(&[0, 128])
            .unwrap_err()
            .contains("check 302 failed")
    );
    Ok(())
}

#[test]
fn word_search_handles_empty_slices_duplicates_and_extremes() -> anyhow::Result<()> {
    let program = compare(&format!(
        "{ENTRY}
         let mut sorted=Vec::new();
         let mut i=0;
         while i<src.len() {{sorted.push(src[i])?;i=i+1;}}
         i=0;
         while i<257 {{
             out.push(words::lower_bound(&sorted,i))?;
             out.push(words::upper_bound(&sorted,i))?;
             i=i+1;
         }}
         sorted.push(4294967295)?;
         out.push(words::lower_bound(&sorted,4294967295))?;
         out.push(words::upper_bound(&sorted,4294967295))?;
         Ok(out)}}\n{WORDS}"
    ))?;
    for input in [&[][..], &[0], &[1, 1, 2, 5, 8, 8, 255], &[255, 255]] {
        let mut expected = Vec::new();
        for key in 0..=256 {
            expected.push(input.partition_point(|&v| u32::from(v) < key) as u32);
            expected.push(input.partition_point(|&v| u32::from(v) <= key) as u32);
        }
        expected.extend([input.len() as u32, input.len() as u32 + 1]);
        assert_eq!(program.run(input).unwrap(), expected);
    }
    Ok(())
}

#[test]
fn same_spelling_in_different_modules_and_root_resolves_locally() -> anyhow::Result<()> {
    let source = format!(
        "{ENTRY}
         out.push(value())?;
         out.push(left::value())?;
         out.push(right::value())?;
         out.push(after())?;
         Ok(out)}}
         fn value()->u32{{return item();}}
         mod left{{
             fn value()->u32{{return item();}}
             fn item()->u32{{return 11;}}
         }}
         fn item()->u32{{return 7;}}
         mod right{{
             fn item()->u32{{return 13;}}
             fn value()->u32{{return item()+left::item();}}
         }}
         fn after()->u32{{return value()+right::item();}}"
    );
    let program = compare(&source)?;
    assert_eq!(program.run(&[]).unwrap(), [7, 11, 24, 20]);
    Ok(())
}

#[test]
fn qualified_mutual_recursion_forwards_borrows_and_preserves_offsets() -> anyhow::Result<()> {
    let source = format!(
        "{ENTRY}
         read :: walk(&src,&mut out,0);
         out.push(math::add(100,math::size(&out)))?;
         Ok(out)}}
         mod read {{
             fn walk(text:&[u8],dst:&mut Vec<u32>,i:u32)->u32{{
                 if i==text.len(){{return i;}}
                 return write::step(&text,&mut dst,i);
             }}
         }}
         mod write {{
             fn step(text:&[u8],dst:&mut Vec<u32>,i:u32)->u32{{
                 dst.push(math::add(i,text[i]))?;
                 return read::walk(&text,&mut dst,i+1);
             }}
         }}
         mod math {{
             fn add(a:u32,b:u32)->u32{{return a+b;}}
             fn size(data:&[u32])->u32{{return data.len();}}
         }}"
    );
    let program = compare(&source)?;
    assert_eq!(program.run(&[3, 8, 1]).unwrap(), [3, 9, 3, 103]);
    assert_eq!(program.run(&[]).unwrap(), [100]);
    let words = program.words();
    let (instructions, _) = words.as_chunks::<3>();
    for (call, definition) in [
        ("read :: walk", "fn walk"),
        ("math::size", "fn size"),
        ("write::step", "fn step"),
        ("math::add", "fn add"),
    ] {
        let offset = source.find(call).unwrap();
        let target = instructions
            .iter()
            .find(|ins| ins[0] == 35 && ins[2] as usize == offset)
            .unwrap_or_else(|| panic!("missing call at {offset} for {call}"))[1]
            as usize;
        assert_eq!(instructions[target][0], 34);
        assert_eq!(
            instructions[target][2] as usize,
            source.find(definition).unwrap()
        );
    }
    Ok(())
}

#[test]
fn modules_coexist_with_enum_tags_variables_and_contextual_names() -> anyhow::Result<()> {
    let source = format!(
        "enum Tag{{A,B}} {ENTRY}
         let Tag=10;
         let mod=20;
         out.push(Tag+Tag()+Tag::B+Tag::B()+mod+mod())?;
         Ok(out)}}
         mod Tag{{fn B()->u32{{return 5;}}}}
         fn Tag()->u32{{return 4;}}
         fn mod()->u32{{return 2;}}"
    );
    assert_eq!(compare(&source)?.run(&[]).unwrap(), [42]);
    Ok(())
}

#[test]
fn malformed_and_duplicate_modules_do_not_leak_functions() -> anyhow::Result<()> {
    let compiler = rebuild()?;
    let item = "fn item()->u32{return 1;}";
    let module = format!("mod m{{{item}}}");
    for suffix in [
        "mod m{}".to_owned(),
        format!("mod {{{item}}}"),
        format!("mod src{{{item}}}"),
        format!("mod n{{{module}}}"),
        format!("mod m{{{item}{item}}}"),
        format!("{module}{module}"),
        format!("mod m{{pub {item}}}"),
        format!("mod m{{enum T{{A}} {item}}}"),
        format!("mod m{{{item}"),
        format!("{module}}}"),
        format!("{item} mod m{{fn read()->u32{{return item();}}}}"),
        format!("{module} fn read()->u32{{return item();}}"),
    ] {
        reject(&compiler, &format!("{ENTRY}Ok(out)}}{suffix}"));
    }
    for call in [
        "item()",
        "unknown::item()",
        "m::missing()",
        "m::item(2)",
        "m:item()",
        "m::()",
        "m::n::item()",
        "m::item",
        "m::item() + 1",
    ] {
        let source = format!("{ENTRY}{call};Ok(out)}}{module}");
        let byte = reject(&compiler, &source);
        if matches!(
            call,
            "item()" | "unknown::item()" | "m::missing()" | "m::item(2)"
        ) {
            assert_eq!(byte, ENTRY.len(), "{source}");
            let span = HostProgram::parse(&source, "main").err().unwrap().span;
            assert_eq!((span.line, span.col), (1, byte + 1), "{source}");
        }
    }
    Ok(())
}

#[test]
fn qualified_calls_preserve_borrow_checks_and_reject_truncation() -> anyhow::Result<()> {
    let compiler = rebuild()?;
    let module = "mod m{fn put(v:&mut Vec<u32>,n:u32)->u32{v.push(n)?;return 0;}
        fn read(v:&[u32])->u32{return v.len();}}";
    for args in [
        "&out,1",
        "&mut out,out.len()",
        "&mut out,m::read(&out)",
        "&mut out",
        "&mut src,1",
    ] {
        reject(
            &compiler,
            &format!("{ENTRY}m::put({args});Ok(out)}}{module}"),
        );
    }
    let source = format!(
        "{ENTRY}m::put(&mut out,1);Ok(out)}}mod m{{fn put(v:&mut Vec<u32>,n:u32)->u32{{v.push(n)?;return 0;}}}}"
    );
    for end in ENTRY.len()..source.len() {
        reject(&compiler, &source[..end]);
    }
    Ok(())
}
