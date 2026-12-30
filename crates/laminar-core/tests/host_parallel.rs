use std::collections::HashSet;

use laminar_core::lang::host::Cpu;

#[test]
fn empty_domains_and_invalid_shapes() -> Result<(), String> {
    let cpu = Cpu::new()?;
    assert_eq!(cpu.stable_partition(&[], &[])?, (vec![], vec![]));
    assert_eq!(cpu.histogram(&[], 0)?, Vec::<u32>::new());
    assert_eq!(cpu.histogram(&[], 3)?, [0, 0, 0]);
    assert_eq!(cpu.scatter(&[], &[])?, Vec::<u32>::new());
    assert_eq!(cpu.radix_sort(&[])?, Vec::<u32>::new());
    assert_eq!(cpu.radix_sort_pairs(&[])?, Vec::<(u32, u32)>::new());
    assert_eq!(cpu.unique(&[])?, Vec::<u32>::new());
    assert_eq!(cpu.segmented_scan(&[], &[], true)?, Vec::<u32>::new());
    assert!(cpu.stable_partition(&[1], &[]).is_err());
    assert!(cpu.scatter(&[1], &[]).is_err());
    assert!(cpu.segmented_scan(&[1], &[], true).is_err());
    assert!(cpu.histogram(&[0], 0).is_err());
    for error in [
        cpu.stable_partition(&[0, 1], &[0, 2]).unwrap_err(),
        cpu.segmented_scan(&[0, 1], &[0, 2], true).unwrap_err(),
        cpu.histogram(&[1, 2], 2).unwrap_err(),
        cpu.scatter(&[4, 8], &[0, 2]).unwrap_err(),
        cpu.scatter(&[4, 8], &[1, 1]).unwrap_err(),
    ] {
        assert!(error.contains("element 1"), "{error}");
    }
    Ok(())
}

#[test]
fn stable_partition_and_radix_preserve_cross_range_order() -> Result<(), String> {
    let values: Vec<u32> = (0..32_771).collect();
    // Repeated full-width keys, including keys differing in only one byte.
    let keys = [u32::MAX, 42, 0, 0xff00, 0x1_0000, 1, 0x0100_0000];
    let pairs: Vec<_> = values
        .iter()
        .map(|&i| (keys[i as usize % keys.len()], i))
        .collect();
    let words: Vec<_> = pairs.iter().map(|p| p.0).collect();
    let mut expected = pairs.clone();
    expected.sort_by_key(|p| p.0);
    let sorted: Vec<_> = expected.iter().map(|p| p.0).collect();
    let mut seen = HashSet::new();
    let first: Vec<_> = words.iter().copied().filter(|v| seen.insert(*v)).collect();
    for workers in [1, 2, 7] {
        let cpu = Cpu::with_threads(workers)?;
        assert_eq!(cpu.radix_sort_pairs(&pairs)?, expected);
        assert_eq!(cpu.radix_sort(&words)?, sorted);
        assert_eq!(cpu.unique(&words)?, first);
        for flags in [
            vec![0; values.len()],
            vec![1; values.len()],
            values.iter().map(|i| i % 2).collect(),
        ] {
            let (yes, no): (Vec<_>, Vec<_>) = values
                .iter()
                .copied()
                .partition(|&i| flags[i as usize] == 1);
            assert_eq!(cpu.stable_partition(&values, &flags)?, (yes, no));
        }
    }
    Ok(())
}

#[test]
fn histogram_and_scatter_check_conflicts_deterministically() -> Result<(), String> {
    let cpu = Cpu::with_threads(8)?;
    let n = 65_537u32;
    let values: Vec<_> = (0..n).collect();
    let mut bins = vec![6; n as usize];
    bins[0] = 1;
    assert_eq!(cpu.histogram(&bins, 7)?, [0, 1, 0, 0, 0, 0, n - 1]);
    bins[17_111] = 7;
    bins[34_000] = 8;
    assert!(
        cpu.histogram(&bins, 7)
            .unwrap_err()
            .contains("element 17111")
    );
    let mut dest: Vec<_> = values.iter().map(|&i| (i + 13) % n).collect();
    let mut expected = values.clone();
    expected.rotate_right(13);
    assert_eq!(cpu.scatter(&values, &dest)?, expected);
    dest[24_000] = dest[1];
    dest[60_000] = u32::MAX;
    let err = cpu.scatter(&values, &dest).unwrap_err();
    assert_eq!(err, "duplicate scatter destination 14 at element 24000");
    dest[0] = n;
    assert!(
        cpu.scatter(&values, &dest)
            .unwrap_err()
            .contains("element 0")
    );
    Ok(())
}

#[test]
fn segmented_scan_resets_carries_and_checks_the_last_add() -> Result<(), String> {
    let n = 32_768;
    let mut heads = vec![0; n];
    for i in [8_192, 8_193, 28_111] {
        heads[i] = 1;
    }
    let mut words = vec![1; n];
    words[8_192] = u32::MAX;
    let mut exclusive = Vec::new();
    let mut inclusive = Vec::new();
    let mut sum = 0;
    for (&x, &head) in words.iter().zip(&heads) {
        if head != 0 {
            sum = 0;
        }
        exclusive.push(sum);
        sum += x;
        inclusive.push(sum);
    }
    for workers in [1, 4, 7] {
        let cpu = Cpu::with_threads(workers)?;
        assert_eq!(cpu.segmented_scan(&words, &heads, false)?, exclusive);
        assert_eq!(cpu.segmented_scan(&words, &heads, true)?, inclusive);
        let mut bad = words.clone();
        bad[8_193] = u32::MAX;
        bad[n - 1] = u32::MAX;
        for mode in [false, true] {
            let err = cpu.segmented_scan(&bad, &heads, mode).unwrap_err();
            assert_eq!(err, "integer overflow at element 8194");
            assert!(cpu.segmented_scan(&[u32::MAX, 1], &[1, 0], mode).is_err());
        }
    }
    Ok(())
}
