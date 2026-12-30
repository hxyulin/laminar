//! Execute specialized unary kernels through Keel and check all 32 lanes.
use super::parser_support::{PARSER, compile};
use laminar_core::lang::{
    lexer::tokenize,
    parser::{Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend},
};
use laminar_keel::KeelJitRuntime;

type UnaryExport<'a> = (&'a str, fn(f32) -> f32);

pub fn check_exports(source: &str, cases: &[UnaryExport<'_>]) -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let module = parse_module_unresolved_with_frontend(
        source,
        None,
        Frontend {
            definitions: Some(&|tokens, request| parser.parse_definition(tokens, request)),
            generics: Some(&|tokens, request| parser.parse_generic(tokens, request)),
            generic_planner: Some(&|request| parser.plan_generic(request)),
            text_planner: Some(&|request| parser.plan_text(request)),
            expansion_planner: Some(&|request| parser.plan_expansion(request)),
            assembly_planner: Some(&|request| parser.plan_assembly(request)),
            value_evaluator: Some(&|request| parser.evaluate_value(request)),
            constant_evaluator: Some(&|op, lhs, rhs| parser.evaluate_constant(op, lhs, rhs)),
            ..Frontend::new(&tokenize)
        },
    )?;
    assert_eq!(module, parse_module_unresolved(source, None)?);
    assert_eq!(module.kernels.len(), cases.len());
    let input: Vec<_> = (-16i16..16)
        .flat_map(|i| f32::from(i).to_ne_bytes())
        .collect();
    for optimize in [false, true] {
        let mut runtime = KeelJitRuntime::with_optimize(optimize)?;
        for (kernel, &(name, oracle)) in module.kernels.iter().zip(cases) {
            runtime.compile_and_load(kernel)?;
            let mut x = input.clone();
            let mut output = vec![0x55; input.len() + 32];
            runtime.launch(name, &mut [&mut x, &mut output[16..]], &[], [1; 3])?;
            let mut expected = vec![0x55; 16];
            expected.extend((-16i16..16).flat_map(|i| oracle(f32::from(i)).to_ne_bytes()));
            expected.extend([0x55; 16]);
            assert_eq!(output, expected, "{name} optimize={optimize}");
            assert_eq!(x, input);
        }
    }
    Ok(())
}
