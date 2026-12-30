use std::rc::Rc;

use laminar_core::lang::host::IntTensor::{I32, U8, U32};
use laminar_runtime::{KernelCache, MetalRuntime, host::IntegerPlanCache};

const WORDS: &str = include_str!("../../../examples/host/integers.lam");
const SCAN: &str = include_str!("../../../examples/host/scan.lam");
const POSTFIX: &str = include_str!("../../../examples/host/postfix.lam");

#[test]
fn integer_plans_bind_each_call_and_distinguish_source_and_entry() -> anyhow::Result<()> {
    let mut cache = IntegerPlanCache::new(4);
    let scale = cache.compile(WORDS, "main")?;
    assert!(Rc::ptr_eq(&scale, &cache.compile(WORDS, "main")?));
    assert_eq!(scale.run_integer(&I32(vec![3, 0]), &[-1])?, U8(vec![0, 1]));
    assert!(scale.run_integer(&I32(vec![i32::MAX]), &[2]).is_err());
    assert_eq!(scale.run_integer(&I32(vec![3]), &[1])?, U8(vec![1]));
    let changed = cache.compile(&WORDS.replace("gain + 1", "gain - 1"), "main")?;
    assert_eq!(changed.run_integer(&I32(vec![0]), &[1])?, U8(vec![0]));
    assert_eq!(scale.run_integer(&I32(vec![0]), &[1])?, U8(vec![1]));
    let exclusive = cache.compile(SCAN, "main")?;
    let inclusive = cache.compile(SCAN, "inclusive")?;
    assert_eq!(
        exclusive.run_integer(&U32(vec![3, 1]), &[])?,
        U32(vec![0, 3])
    );
    assert_eq!(
        inclusive.run_integer(&U32(vec![3, 1]), &[])?,
        U32(vec![3, 4])
    );
    Ok(())
}

#[test]
fn integer_cache_evicts_least_recent_hit_and_never_caches_failure() -> anyhow::Result<()> {
    let mut cache = IntegerPlanCache::new(2);
    let a = cache.compile(SCAN, "main")?;
    let b = cache.compile(SCAN, "inclusive")?;
    for (source, entry) in [
        ("fn", "main"),
        (SCAN, "absent"),
        (
            "fn main(x:u32[N])->Result<u32[N]>{let g=Gpu::new(1)?;g.inclusive_scan(&x)}",
            "main",
        ),
        (
            "fn main(x:f32[N])->Result<f32[N]>{let cpu=Cpu::new()?;cpu.map(&x,|v|v)}",
            "main",
        ),
    ] {
        assert!(cache.compile(source, entry).is_err());
    }
    assert!(Rc::ptr_eq(&b, &cache.compile(SCAN, "inclusive")?));
    assert!(Rc::ptr_eq(&a, &cache.compile(SCAN, "main")?));
    let staged = cache.compile_staged(SCAN, "main")?;
    assert!(!Rc::ptr_eq(&a, &staged));
    assert!(Rc::ptr_eq(&a, &cache.compile(SCAN, "main")?));
    assert!(!Rc::ptr_eq(&b, &cache.compile(SCAN, "inclusive")?));
    cache.clear();
    assert!(!Rc::ptr_eq(&a, &cache.compile(SCAN, "main")?));
    drop(cache);
    assert_eq!(b.run_integer(&U32(vec![4, 1]), &[])?, U32(vec![4, 5]));
    let mut disabled = IntegerPlanCache::new(0);
    assert!(!Rc::ptr_eq(
        &disabled.compile(SCAN, "main")?,
        &disabled.compile(SCAN, "main")?
    ));
    Ok(())
}

#[test]
fn cached_metal_plans_keep_correct_bindings_and_survive_eviction() -> anyhow::Result<()> {
    if !cfg!(feature = "standard") || !MetalRuntime::is_available(&KernelCache::default_dir()?) {
        anyhow::ensure!(
            std::env::var("LAMINAR_REQUIRE_METAL").as_deref() != Ok("1"),
            "Metal required"
        );
        return Ok(());
    }
    let mut cache = IntegerPlanCache::new(2);
    let gpu = POSTFIX.replace("Cpu::new()", "Gpu::new(0)");
    let optimized = cache.compile(&gpu, "main")?;
    let staged = cache.compile_staged(&gpu, "main")?;
    assert!(optimized.uses_bounded_metal_plan());
    assert!(!staged.uses_bounded_metal_plan());
    assert!(Rc::ptr_eq(&optimized, &cache.compile(&gpu, "main")?));
    assert!(Rc::ptr_eq(&staged, &cache.compile_staged(&gpu, "main")?));
    let cpu = cache.compile(POSTFIX, "main")?;
    assert!(!cpu.uses_bounded_metal_plan());
    drop(cache);
    for plan in [cpu, optimized, staged] {
        assert!(plan.run_integer(&U8(vec![32]), &[]).is_err());
        assert_eq!(
            plan.run_integer(&U8(b"2 3 +".to_vec()), &[])?,
            U32(vec![2, 3, 10])
        );
    }
    Ok(())
}
