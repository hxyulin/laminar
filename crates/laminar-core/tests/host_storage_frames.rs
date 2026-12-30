//! Exercise shrinking operations without either source frontend.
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
fn shrink_in_helper_preserves_caller_and_releases_capacity() {
    // out.push(100 + take(&mut values)). The callee pops 4, truncates
    // [3] to zero, then returns 4. Two pushes must fit the original limit.
    let program = decode(&[
        (2, 0),
        (2, 0),
        (3, 3),
        (9, 1),
        (3, 4),
        (9, 1),
        (3, 100),
        (45, 1),
        (35, 14),
        (10, 0),
        (9, 2),
        (5, 1),
        (9, 2),
        (24, 2),
        (34, 1),
        (43, 0),
        (56, 0),
        (39, 1),
        (3, 0),
        (54, 0),
        (37, 1),
        (36, 0),
    ])
    .unwrap();
    let limits = WordLimits {
        steps: 30,
        words: 2,
    };
    assert_eq!(program.run_with_limits(&[], limits).unwrap(), [104, 0]);
}

#[test]
fn truncate_counts_records_and_rejects_overflow_before_multiplying() {
    let mut ops = [
        (26, 2),
        (3, 11),
        (3, 12),
        (9, 1),
        (3, 21),
        (3, 22),
        (9, 1),
        (3, 1),
        (53, 1),
        (5, 1),
        (3, 32),
        (9, 1),
        (24, 1),
    ];
    let limits = WordLimits {
        steps: 20,
        words: 4,
    };
    assert_eq!(
        decode(&ops).unwrap().run_with_limits(&[], limits).unwrap(),
        [11, 12, 1, 32]
    );
    ops[7].1 = 1 << 31;
    assert_eq!(
        decode(&ops).unwrap().run(&[]).unwrap_err(),
        "truncate length 2147483648 exceeds vector length 2 at program byte 8"
    );
}

#[test]
fn receiver_and_operand_types_are_checked_before_execution() {
    let bad: &[&[Op]] = &[
        &[(2, 0), (55, 0), (9, 1), (24, 1)], // source
        &[(2, 0), (3, 0), (53, 0), (24, 1)],
        &[(2, 0), (55, 2), (9, 1), (24, 1)],  // unknown slot
        &[(26, 1), (55, 1), (9, 1), (24, 1)], // even a one-word record cannot pop
        &[(2, 0), (1, 0), (3, 0), (53, 2), (24, 1)], // scalar
        &[(2, 0), (53, 1), (24, 1)],          // missing length
        &[(2, 0), (44, 0), (53, 1), (24, 1)], // reference as length
        &[(2, 0), (56, 1), (9, 1), (24, 1)],  // entry cannot use reference operations
        &[(2, 0), (3, 0), (54, 1), (24, 1)],
    ];
    for &ops in bad {
        assert!(decode(ops).is_err(), "{ops:?}");
    }
    for param in [41, 42, 43] {
        let prefix = [(2, 0), (24, 1), (34, 1), (param, 0)];
        let (pop, truncate) = if param == 43 {
            // A helper cannot address the entry's storage directly.
            ((55, 1), (53, 1))
        } else {
            // Neither kind of shared slice is writable.
            ((56, 0), (54, 0))
        };
        assert!(decode(&[&prefix[..], &[pop, (36, 0)]].concat()).is_err());
        assert!(decode(&[&prefix[..], &[(3, 0), truncate, (3, 0), (36, 0)]].concat()).is_err());
    }
}

#[test]
fn pop_cannot_mutate_a_pending_argument() {
    for (borrow, reborrow, param) in [(44, 46, 42), (45, 47, 43)] {
        let ops = [
            (2, 0),
            (borrow, 1),
            (55, 1),
            (35, 6),
            (9, 1),
            (24, 1),
            (34, 2),
            (param, 0),
            (37, 1),
            (36, 0),
        ];
        assert_eq!(
            decode(&ops).unwrap_err(),
            "write to borrowed vector at program byte 2"
        );
        let ops = [
            (2, 0),
            (24, 1),
            (34, 1),
            (43, 0),
            (reborrow, 0),
            (56, 0),
            (35, 8),
            (36, 0),
            (34, 2),
            (param, 0),
            (37, 1),
            (36, 0),
        ];
        assert_eq!(
            decode(&ops).unwrap_err(),
            "write to borrowed vector at program byte 5"
        );
    }
}
