//! The scalar checker runs before Rust lowers a body and cannot accept an invalid one.
use std::cell::{Cell, RefCell};

use laminar_core::{
    dsl::{ScalarIssue as I, ScalarKernelSpec},
    lang::{
        LamModule, ParseError, Span,
        lexer::tokenize,
        parser::{
            Frontend, ScalarChecker, parse_module_unresolved, parse_module_unresolved_with_frontend,
        },
    },
};

const SOURCE: &str = "// One line above the kernel.
kernel k(act x: f32, out y: f32, param n: u32) { map i in 0..n { y[i] = x[i]; } }";

fn parse(source: &str, checker: &ScalarChecker<'_>) -> Result<LamModule, ParseError> {
    let frontend = Frontend {
        scalar_checker: Some(checker),
        ..Frontend::new(&tokenize)
    };
    parse_module_unresolved_with_frontend(source, None, frontend)
}

#[test]
fn checker_receives_every_scalar_body() -> anyhow::Result<()> {
    let bodies = RefCell::new(Vec::<ScalarKernelSpec>::new());
    let source = format!(
        "{SOURCE}
        fn twice(v: f32) -> f32 {{ return v + v; }}
        kernel t<comptime S: u32>(act x: f32, out y: f32, param n: u32) {{
            map i in 0..n {{ y[i] = twice(x[i]) * S; }}
        }}
        export t<2>;
        kernel c(act x: f32, out y: f32, param n: u32) {{
            schedule {{ threads: 32 }}
            grid (n, 1, 1);
            intrinsic cpu {{ body r#\";\"#; }}
        }}"
    );
    let module = parse(&source, &|spec| {
        bodies.borrow_mut().push(spec.clone());
        Ok(spec.check())
    })?;
    assert_eq!(module, parse_module_unresolved(&source, None)?);
    let bodies = bodies.into_inner();
    assert_eq!(bodies.len(), 2);
    // Templates and helper calls are expanded before the check.
    assert!(!format!("{bodies:?}").contains("twice"));
    Ok(())
}

#[test]
fn issues_and_checker_failures_are_terminal() {
    let calls = Cell::new(0);
    let error = parse(SOURCE, &|_| {
        calls.set(calls.get() + 1);
        Ok(Err(I::FlatIndex))
    })
    .unwrap_err();
    assert_eq!(calls.get(), 1);
    assert_eq!(error.span.line, 2);
    assert_eq!(
        error.message,
        "failed to desugar scalar kernel `k` to BlockIr: 2D indexing `buf[r, c]` is only valid \
         inside `reduce_rows` kernels"
    );

    let span = Span { line: 7, col: 3 };
    let error = parse(SOURCE, &|_| Err(ParseError::new(span, "stopped"))).unwrap_err();
    assert_eq!((error.span, error.message.as_str()), (span, "stopped"));
}

#[test]
fn rust_rejects_a_body_that_the_checker_accepts() {
    let source = SOURCE.replace("= x[i]", "= z");
    let expected = parse_module_unresolved(&source, None).unwrap_err();
    assert!(expected.message.contains("undefined variable `z`"));
    let error = parse(&source, &|_| Ok(Ok(()))).unwrap_err();
    assert_eq!(error, expected);
}
