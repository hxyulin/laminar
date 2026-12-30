//! Check the external schedule grammar boundary independently of its bytecode.

use laminar_core::lang::{
    LamModule, ParseError, Span,
    lexer::tokenize,
    parser::{
        Frontend, ScheduleEvent as E, ScheduleParser, ScheduleRequest, ScheduleSyntax,
        parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};

fn parse(src: &str, parser: &ScheduleParser<'_>) -> Result<LamModule, ParseError> {
    parse_module_unresolved_with_frontend(
        src,
        None,
        Frontend {
            schedules: Some(parser),
            ..Frontend::new(&tokenize)
        },
    )
}

fn threads() -> ScheduleSyntax {
    ScheduleSyntax {
        consumed: 5,
        events: vec![(E::Open, 0), (E::Field, 1), (E::Value, 3), (E::Close, 4)],
        error: None,
    }
}

#[test]
fn tile_arguments_and_attributes_survive_template_expansion() {
    let src = r"
        #[occupancy(min_blocks = 2, max_spills = 0)]
        #[pdl(enabled = true, trigger = early_stage(0))]
        kernel transform<T: dtype>(out y: T) {
            map i in 0..8 { y[i] = 1.0; }
            schedule { threads: 64, bind(i, dim = block_x); }
        }
        export transform<f32> as bound;";
    let actual = parse(src, &|_, request| {
        assert_eq!(request, ScheduleRequest::Tile);
        Ok(ScheduleSyntax {
            consumed: 15,
            events: vec![
                (E::Open, 0),
                (E::Field, 1),
                (E::Value, 3),
                (E::Transform, 5),
                (E::Positional, 7),
                (E::Value, 7),
                (E::Key, 9),
                (E::Value, 11),
                (E::EndArgs, 12),
                (E::Close, 14),
            ],
            error: None,
        })
    })
    .unwrap();
    let expected = parse_module_unresolved(src, None).unwrap();
    assert_eq!(actual, expected);
    let schedule = &actual.kernels[0].schedule;
    assert_eq!(schedule.transforms.len(), 1);
    assert_eq!(schedule.occupancy.min_blocks_per_sm, 2);
    assert!(schedule.pdl.enabled);
}

#[test]
fn invalid_schedule_events_cannot_lose_fields_or_skip_following_members() {
    let src = "kernel k() { map i in 0..8 {} schedule { threads: 32 } tune {} }";
    assert_eq!(
        parse(src, &|_, _| Ok(threads())).unwrap(),
        parse_module_unresolved(src, None).unwrap()
    );
    for (index, wrong) in [
        (0, (E::Open, 1)),
        (1, (E::Transform, 1)),
        (2, (E::Value, usize::MAX)),
        (2, (E::Expr, 3)),
        (3, (E::Close, 7)),
    ] {
        let mut syntax = threads();
        syntax.events[index] = wrong;
        assert!(parse(src, &|_, _| Ok(syntax.clone())).is_err());
    }
    for consumed in [0, 1, 2, 8, 10, usize::MAX] {
        let mut syntax = threads();
        syntax.consumed = consumed;
        syntax.events[3].1 = consumed.saturating_sub(1);
        assert!(parse(src, &|_, _| Ok(syntax.clone())).is_err());
    }
    for index in 0..threads().events.len() {
        let mut syntax = threads();
        syntax.events.remove(index);
        assert!(parse(src, &|_, _| Ok(syntax.clone())).is_err());
    }
}

#[test]
fn earlier_semantic_errors_precede_trailing_syntax_errors() {
    let error = ParseError::new(Span { line: 5, col: 9 }, "external grammar stopped");
    for n in ["1", "4294967296"] {
        let src = format!("kernel k() {{ schedule {{ threads: {n}, ? }} }}");
        let actual = parse(&src, &|_, _| {
            let mut syntax = threads();
            syntax.events.pop();
            syntax.error = Some(error.clone());
            Ok(syntax)
        })
        .unwrap_err();
        if n == "1" {
            assert_eq!(actual, error);
        } else {
            assert_eq!(actual, parse_module_unresolved(&src, None).unwrap_err());
        }
    }
}
