//! Typed frontend hooks for higher-order arguments and compile-time binary expressions.
use laminar_core::{
    dsl::KernelBody,
    lang::{
        ComptimeValue::Int,
        lexer::tokenize,
        parser::{
            ConstantDecision as C, ConstantOp, Frontend, SignatureDecision as S,
            parse_module_unresolved, parse_module_unresolved_with_frontend,
        },
    },
};

#[test]
fn invalid_parameter_positions_cannot_index_into_a_signature() {
    let src = "
        fn square(x: f32) -> f32 { x * x }
        kernel apply<comptime Ep: fn(f32) -> f32>(act x: f32, out y: f32, param n: u32) {
            map i in 0..n { y[i] = Ep(x[i]); }
        }
        export apply<square> as result;";
    parse_module_unresolved(src, None).unwrap();
    for decision in [S::Parameter(1), S::Parameter(usize::MAX), S::Unknown] {
        let frontend = Frontend {
            signature_checker: Some(&|name, sig, def| {
                assert_eq!(name, "square");
                assert_eq!(def.unwrap().name, name);
                assert_eq!(sig.params, ["f32"]);
                Ok(decision)
            }),
            ..Frontend::new(&tokenize)
        };
        let error = parse_module_unresolved_with_frontend(src, None, frontend).unwrap_err();
        assert!(
            error
                .message
                .contains("invalid higher-order signature decision")
        );
    }
}

#[test]
fn evaluated_results_feed_the_next_operation_and_launch_geometry() {
    let src = "
        comptime fn width(n: u32) -> u32 { n + 2 * 3 }
        kernel k() {
            block { let x = 1u; }
            schedule { threads: width(1); }
        }";
    let frontend = Frontend {
        constant_evaluator: Some(&|op, lhs, rhs| {
            Ok(C::Value(match (op, lhs, rhs) {
                (ConstantOp::Mul, Int(2), Int(3)) => Int(7),
                (ConstantOp::Add, Int(1), Int(7)) => Int(32),
                other => panic!("unexpected operation {other:?}"),
            }))
        }),
        ..Frontend::new(&tokenize)
    };
    let module = parse_module_unresolved_with_frontend(src, None, frontend).unwrap();
    let KernelBody::BlockKernel(block) = &module.kernels[0].body else {
        panic!("expected block kernel");
    };
    assert_eq!(block.launch.block_dim, [32, 1, 1]);
}

#[test]
fn signed_overflow_wraps_in_functions_and_template_expressions() {
    let src = "
        comptime fn quot(n: i64) -> i64 { n / -1 }
        comptime fn rem(n: i64) -> i64 { n % -1 }
        kernel k<comptime Width: u32>() {
            block { let x = 1u; }
            schedule { threads: Width; }
        }
        export k<quot(-9223372036854775807 - 1) - (-9223372036854775807 - 1) + 32> as quotient;
        export k<rem(-9223372036854775807 - 1) + 32> as remainder;
        export k<((-9223372036854775807 - 1) / -1) - (-9223372036854775807 - 1) + 32> as div_op;
        export k<((-9223372036854775807 - 1) % -1) + 32> as rem_op;
        export k<-(-9223372036854775807 - 1) - (-9223372036854775807 - 1) + 32> as neg_op;";
    let module = parse_module_unresolved(src, None).unwrap();
    assert_eq!(module.kernels.len(), 5);
    for kernel in &module.kernels {
        let KernelBody::BlockKernel(block) = &kernel.body else {
            panic!("expected block kernel");
        };
        assert_eq!(block.launch.block_dim, [32, 1, 1]);
    }
}

#[test]
fn value_decisions_flow_through_user_calls_and_return_types() {
    use laminar_core::lang::{
        ComptimeUnaryOp::Neg,
        parser::{ValueDecision as D, ValueRequest as R},
    };

    let src = "
        comptime fn width(n: u32) -> u32 { max(-n, 0u) }
        kernel k() {
            block { let x = 1u; }
            schedule { threads: width(1); }
        }";
    let frontend = Frontend {
        value_evaluator: Some(&|request| {
            Ok(match request {
                R::Builtin("width", [Int(1)]) => D::UnknownBuiltin,
                R::Coerce("u32", Int(1)) => D::Value(Int(4)),
                R::Unary(Neg, Int(4)) => D::Value(Int(16)),
                R::Builtin("max", [Int(16), Int(0)]) => D::Value(Int(64)),
                R::Coerce("u32", Int(64)) => D::Value(Int(32)),
                other => panic!("unexpected request {other:?}"),
            })
        }),
        ..Frontend::new(&tokenize)
    };
    let module = parse_module_unresolved_with_frontend(src, None, frontend).unwrap();
    let KernelBody::BlockKernel(block) = &module.kernels[0].body else {
        panic!("expected block kernel");
    };
    assert_eq!(block.launch.block_dim, [32, 1, 1]);
}

#[test]
fn template_decisions_control_rhs_evaluation() {
    use laminar_core::lang::{
        ComptimeBinOp::And,
        ComptimeValue::Bool,
        parser::{ValueDecision as D, ValueRequest as R},
    };

    let src = "
        kernel k<comptime Flag: bool>() {
            block { let x = 1u; }
            schedule { threads: 32; }
        }
        export k<true && unknown()> as result;";
    let expected = parse_module_unresolved(src, None).unwrap_err();
    assert!(
        expected.message.contains("unknown `comptime fn`"),
        "{expected}"
    );
    let parse = |decision: D| {
        let frontend = Frontend {
            value_evaluator: Some(&|request| {
                assert_eq!(request, R::ShortCircuit(And, true));
                Ok(decision.clone())
            }),
            ..Frontend::new(&tokenize)
        };
        parse_module_unresolved_with_frontend(src, None, frontend)
    };
    assert_eq!(parse(D::NeedRhs).unwrap_err(), expected);
    assert_eq!(parse(D::Value(Bool(true))).unwrap().kernels.len(), 1);
    assert!(
        parse(D::Value(Int(0)))
            .unwrap_err()
            .message
            .contains("invalid compile-time value decision")
    );
}

#[test]
fn invalid_cast_reply_cannot_index_missing_argument() {
    use laminar_core::lang::parser::{ValueDecision as D, ValueRequest as R};

    let src = "kernel k() { block { let x = 1u; } schedule { threads: u32(); } }";
    let frontend = Frontend {
        value_evaluator: Some(&|request| {
            assert_eq!(request, R::Builtin("u32", &[]));
            Ok(D::InvalidCast)
        }),
        ..Frontend::new(&tokenize)
    };
    let error = parse_module_unresolved_with_frontend(src, None, frontend).unwrap_err();
    assert!(
        error
            .message
            .contains("invalid compile-time value decision")
    );
}
