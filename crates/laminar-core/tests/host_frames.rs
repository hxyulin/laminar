//! The wire format must be safe to decode independently of either compiler.
use laminar_core::lang::host::{WordLimits, WordProgram};

fn decode(ops: &[(u32, u32)]) -> Result<WordProgram, String> {
    let words: Vec<_> = ops
        .iter()
        .enumerate()
        .flat_map(|(pc, &(op, arg))| [op, arg, pc as u32])
        .collect();
    WordProgram::decode(&words)
}

#[test]
fn call_keeps_arguments_in_order_and_preserves_the_callers_stack() {
    // main computes 100 + difference_plus_one(20, 7), then returns
    // that result alongside its unchanged local. The helper uses a nested
    // zero-argument call and stores its result into a mutable local.
    let code = decode(&[
        (2, 0),
        (3, 20),
        (39, 0),
        (3, 100),
        (37, 0),
        (3, 7),
        (35, 13),
        (10, 0),
        (9, 1),
        (37, 0),
        (9, 1),
        (40, 1),
        (24, 1),
        (34, 2),
        (37, 0),
        (37, 1),
        (11, 0),
        (39, 2),
        (37, 2),
        (35, 24),
        (10, 0),
        (38, 2),
        (37, 2),
        (36, 0),
        (34, 0),
        (3, 1),
        (36, 0),
    ])
    .unwrap();
    assert_eq!(code.run(b"").unwrap(), [114, 20]);
    assert_eq!(WordProgram::decode(&code.words()).unwrap(), code);
}

#[test]
fn recursive_calls_return_early_and_restore_each_parameter() {
    // factorial(n) returns one when n == 0. Each recursive multiplication
    // leaves n on the caller's operand stack until its callee has returned.
    let code = decode(&[
        (2, 0),
        (5, 0),
        (35, 5),
        (9, 1),
        (24, 1),
        (34, 1),
        (37, 0),
        (21, 15),
        (37, 0),
        (37, 0),
        (3, 1),
        (11, 0),
        (35, 5),
        (12, 0),
        (36, 0),
        (3, 1),
        (36, 0),
    ])
    .unwrap();
    assert_eq!(code.run(&[0; 6]).unwrap(), [720]);
    assert_eq!(code.run(&[]).unwrap(), [1]);
    assert!(
        code.run(&[0; 13])
            .unwrap_err()
            .contains("integer overflow at program byte 13")
    );
    assert_eq!(
        code.run(&[0; 1024]).unwrap_err(),
        "call depth exceeds 1024 at program byte 12"
    );
    assert!(
        code.run_with_limits(
            &[0; 42],
            WordLimits {
                steps: 10,
                words: 1
            }
        )
        .unwrap_err()
        .contains("instruction budget exhausted")
    );
    assert_eq!(code.run(&[0; 3]).unwrap(), [6]);
}

#[test]
fn invalid_frames_and_cross_body_control_flow_fail_before_execution() {
    let bad: &[&[(u32, u32)]] = &[
        &[(35, 1), (9, 1)], // call into the entry
        &[(35, u32::MAX), (9, 1)],
        &[(3, 1), (36, 0)], // scalar return in the entry
        &[(37, 0), (9, 1)],
        &[(3, 1), (38, 0)],
        &[(3, 1), (39, 1)],
        &[(40, 1)],
        &[(22, 4), (3, 1), (39, 0), (37, 0), (9, 1)], // skip a binding
        &[(3, 1), (39, 0), (3, 0), (40, 1), (9, 1)],  // leave mid-expression
        &[(3, 1), (39, 0), (22, 5), (40, 1)],
        // Sibling scopes have equal depth but distinct Bind instructions.
        &[
            (3, 1),
            (39, 0),
            (22, 7),
            (40, 1),
            (3, 2),
            (39, 0),
            (37, 0),
            (9, 1),
        ],
    ];
    for body in bad {
        let ops = [&[(2, 0)][..], body, &[(24, 1)]].concat();
        assert!(decode(&ops).is_err(), "{ops:?}");
    }
    // Prefix contains a valid call and a one-argument function header.
    let entry = [(2, 0), (3, 12), (35, 5), (9, 1), (24, 1), (34, 1)];
    let bad: &[&[(u32, u32)]] = &[
        &[],
        &[(36, 0)],
        &[(3, 1)],
        &[(3, 1), (36, 1)],
        &[(37, 0), (37, 0), (36, 0)],
        &[(37, 1), (36, 0)],
        &[(5, 0), (36, 0)],                                      // source read
        &[(3, 0), (6, 1), (36, 0)],                              // vector read
        &[(40, 1), (3, 0), (36, 0)],                             // drop a parameter
        &[(22, 4), (37, 0), (36, 0)],                            // jump into entry
        &[(22, 5), (37, 0), (36, 0)],                            // jump onto header
        &[(22, 10), (37, 0), (36, 0), (34, 0), (3, 0), (36, 0)], // jump into sibling
        &[(37, 0), (34, 0), (3, 0), (36, 0)],                    // fall through to sibling
    ];
    for body in bad {
        let ops = [&entry[..], body].concat();
        assert!(decode(&ops).is_err(), "{ops:?}");
    }
    assert!(decode(&[(2, 0), (35, 4), (9, 1), (24, 1), (34, 1), (37, 0), (36, 0)]).is_err());
}
