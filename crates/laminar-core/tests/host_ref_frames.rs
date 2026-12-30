//! Exercise the portable verifier independently of either source frontend.
use laminar_core::lang::host::{WordLimits, WordProgram};

type Op = (u32, u32);

fn decode(ops: &[Op]) -> Result<WordProgram, String> {
    let words = ops
        .iter()
        .enumerate()
        .flat_map(|(pc, &(op, arg))| [op, arg, pc as u32])
        .collect::<Vec<_>>();
    WordProgram::decode(&words)
}

#[test]
fn forwarding_preserves_owner_and_pending_operands() {
    // out.push(100 + write(&mut out, &src)); write forwards both arguments
    // to copy, replaces its first word, then calls read(&out).
    let code = decode(&[
        (2, 0),
        (3, 100),
        (45, 1),
        (44, 0),
        (35, 8),
        (10, 0),
        (9, 1),
        (24, 1),
        (34, 2),
        (43, 0),
        (41, 1),
        (47, 0),
        (46, 1),
        (35, 21),
        (52, 0),
        (3, 0),
        (3, 4),
        (50, 0),
        (46, 0),
        (35, 31),
        (36, 0),
        (34, 2),
        (43, 0),
        (41, 1),
        (3, 0),
        (49, 1),
        (51, 0),
        (48, 1),
        (51, 0),
        (48, 0),
        (36, 0),
        (34, 1),
        (42, 0),
        (3, 1),
        (49, 0),
        (36, 0),
    ])
    .unwrap();
    assert_eq!(
        code.run(&[]).unwrap_err(),
        "read index 0 out of bounds at program byte 25"
    );
    assert_eq!(code.run(b"abc").unwrap(), [4, 3, 103]);
    let err = code
        .run_with_limits(
            b"abc",
            WordLimits {
                steps: 100,
                words: 1,
            },
        )
        .unwrap_err();
    assert_eq!(
        err,
        "arena capacity 1 words exceeded, need at least 2 at program byte 28"
    );
    assert_eq!(code.run(b"ab").unwrap(), [4, 2, 102]);
}

#[test]
fn references_cannot_be_forged_leaked_or_upgraded() {
    // An unused helper must still have a valid signature and operations.
    let prefix = [(2, 0), (24, 1), (34, 2)];
    let bad: &[&[Op]] = &[
        &[(42, 2), (3, 0)],                                     // nonexistent parameter
        &[(42, 0), (43, 0), (3, 0)],                            // duplicate
        &[(43, 1), (42, 0), (3, 0)],                            // unsorted
        &[(3, 1), (42, 0)],                                     // metadata in body
        &[(41, 0), (22, 3), (3, 0)],                            // jump to metadata
        &[(42, 0), (37, 0)],                                    // read a handle as a word
        &[(41, 0), (3, 1), (38, 0), (3, 1)],                    // overwrite handle
        &[(43, 0), (46, 0)],                                    // return a reference
        &[(43, 0), (46, 0), (39, 2), (37, 2)],                  // bind a reference
        &[(43, 0), (46, 0), (52, 0), (3, 1)],                   // discard a reference
        &[(43, 0), (46, 0), (3, 1), (10, 0)],                   // arithmetic on a reference
        &[(41, 0), (3, 1), (51, 0), (3, 1)],                    // append to source
        &[(42, 0), (3, 0), (3, 1), (50, 0), (3, 1)],            // write to shared slice
        &[(43, 0), (48, 1)],                                    // read length of a scalar
        &[(43, 0), (3, 1), (49, 1)],                            // index a scalar
        &[(3, 1), (52, 1), (3, 1)],                             // noncanonical discard
        &[(44, 0), (35, 6), (36, 0), (34, 1), (41, 0), (3, 1)], // capture main
        &[(42, 0), (47, 0), (35, 7), (36, 0), (34, 1), (43, 0), (3, 1)], // upgrade
    ];
    for &body in bad {
        let ops = [&prefix[..], body, &[(36, 0)]].concat();
        assert!(decode(&ops).is_err(), "{ops:?}");
    }
    for (arg, param) in [
        ((3, 1), 43),
        ((44, 0), 42),
        ((44, 1), 41),
        ((44, 1), 43),
        ((45, 0), 43),
        ((45, 1), 42),
        ((44, 2), 42),
        ((46, 1), 42),
    ] {
        let ops = [
            (2, 0),
            arg,
            (35, 5),
            (9, 1),
            (24, 1),
            (34, 1),
            (param, 0),
            (48, 0),
            (36, 0),
        ];
        assert!(decode(&ops).is_err(), "{ops:?}");
    }
    // Entry slot one may hold a scalar or record, neither of which is a plain vector.
    for decl in [(1, 0), (26, 1)] {
        assert!(
            decode(&[
                decl,
                (2, 0),
                (45, 1),
                (35, 6),
                (9, 2),
                (24, 2),
                (34, 1),
                (43, 0),
                (48, 0),
                (36, 0)
            ])
            .is_err()
        );
    }
}

#[test]
fn shared_arguments_survive_nested_calls_and_block_conflicting_accesses() {
    // consume(&out, len(&out), &out) holds one shared reference across len.
    let good = [
        (2, 0),
        (44, 1),
        (44, 1),
        (35, 13),
        (44, 1),
        (35, 8),
        (9, 1),
        (24, 1),
        (34, 3),
        (42, 0),
        (42, 2),
        (37, 1),
        (36, 0),
        (34, 1),
        (42, 0),
        (48, 0),
        (36, 0),
    ];
    assert_eq!(decode(&good).unwrap().run(&[]).unwrap(), [0]);
    // Change one argument and its matching signature to exclusive. Returning
    // from len must leave the first argument's loan active.
    for (arg, param) in [(1, 9), (2, 14), (4, 10)] {
        let mut bad = good;
        bad[arg].0 = 45;
        bad[param].0 = 43;
        assert!(
            decode(&bad)
                .unwrap_err()
                .contains("conflicting vector borrows")
        );
    }
    // Direct reads of the same slot while constructing later arguments.
    for read in [vec![(5, 1)], vec![(3, 0), (6, 1)]] {
        let target = 5 + read.len() as u32;
        let ops = [
            &[(2, 0), (45, 1)][..],
            &read,
            &[
                (35, target),
                (9, 1),
                (24, 1),
                (34, 2),
                (43, 0),
                (37, 1),
                (36, 0),
            ],
        ]
        .concat();
        assert!(
            decode(&ops)
                .unwrap_err()
                .contains("read of mutably borrowed vector")
        );
    }
    let ops = [
        (2, 0),
        (24, 1),
        (34, 1),
        (43, 0),
        (47, 0),
        (48, 0),
        (35, 8),
        (36, 0),
        (34, 2),
        (43, 0),
        (37, 1),
        (36, 0),
    ];
    assert!(
        decode(&ops)
            .unwrap_err()
            .contains("read of mutably borrowed vector")
    );
}
