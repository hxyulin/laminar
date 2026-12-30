use laminar_core::lang::host::{
    Device, HostProgram,
    IntTensor::{U8, U32},
    IntegerDiagnostic,
};
use laminar_runtime::{
    KernelCache, MetalRuntime,
    host::{HostExecutable, IntegerCosts, IntegerPlacement, PlacementChoice},
};

const POSTFIX: &str = include_str!("../../../examples/host/postfix.lam");
const PAIR: &str = r"
kernel add(x:u32[N],amount:u32)->u32[N] {map i in 0..N {x[i]+amount}}
kernel sub(x:u32[N],amount:u32)->u32[N] {map i in 0..N {x[i]-amount}}
fn first(x:u32[N],a:u32,b:u32)->Result<u32[N]>{
    let c=Cpu::new()?;
    let y=c.run(add,&x,a)?;
    c.run(add,&y,b)
}
fn second(x:u32[N],a:u32,b:u32)->Result<u32[N]>{
    let g=Gpu::new(0)?;
    let z=g.run(add,&x,a)?;
    g.run(add,&z,b)
}";

fn postfix_pair() -> String {
    let (_, entry) = POSTFIX.split_once("fn main").unwrap();
    format!(
        "{POSTFIX}\nfn metal{}",
        entry.replace("Cpu::new()", "Gpu::new(0)")
    )
}

#[test]
fn rejects_semantic_mismatches_before_opening_devices() -> anyhow::Result<()> {
    let compare = |src: &str, entry: &str, other: &str, second: &str| -> anyhow::Result<_> {
        let a = HostProgram::parse(src, entry)?;
        let b = HostProgram::parse(other, second)?;
        Ok(a.integer()
            .unwrap()
            .check_placement_pair(b.integer().unwrap()))
    };
    assert_eq!(
        compare(PAIR, "first", &format!("\n{PAIR}"), "second")??,
        [Device::Cpu, Device::Gpu(0)]
    );
    assert!(
        compare(
            PAIR,
            "first",
            &PAIR.replace("x[i]+amount", "x[i]*amount"),
            "second"
        )?
        .is_err()
    );
    for src in [
        PAIR.replace("g.run(add,&z,b)", "g.run(sub,&z,b)"),
        PAIR.replace("g.run(add,&z,b)", "g.run(add,&z,a)"),
        PAIR.replace("g.run(add,&z,b)", "g.run(add,&x,b)"),
        PAIR.replace(
            "second(x:u32[N],a:u32,b:u32)",
            "second(x:u32[N],b:u32,a:u32)",
        ),
        PAIR.replace("Gpu::new(0)", "Gpu::new(1)"),
        PAIR.replace("Gpu::new(0)?;", "Gpu::new(0)?; let d=Cpu::new()?;")
            .replace("g.run(add,&z,b)", "d.run(add,&z,b)"),
    ] {
        assert!(compare(&src, "first", &src, "second")?.is_err(), "{src}");
    }
    let src = postfix_pair();
    let src = src.replace(
        "    let code = cpu.run(encode, &tokens)?;\n    validate_stack(code)",
        "    cpu.run(encode, &tokens)",
    );
    // Remove just one validator while keeping both entry bodies in one module.
    let different = format!(
        "{POSTFIX}\nfn metal{}",
        src.split_once("fn metal").unwrap().1
    );
    assert!(compare(&different, "main", &different, "metal")?.is_err());
    Ok(())
}

#[test]
fn cpu_alone_never_creates_an_implicit_device() -> anyhow::Result<()> {
    let host = HostExecutable::compile(&HostProgram::parse(PAIR, "first")?)?;
    assert!(IntegerPlacement::new(&host, &host).is_err());
    assert_eq!(host.run_integer(&U32(vec![1]), &[2, 3])?, U32(vec![6]));
    Ok(())
}

const ZERO: IntegerCosts = IntegerCosts {
    startup_ns: 0,
    compute_ns_per_element: 0,
    transfer_ns_per_byte: 0,
    max_bytes: u64::MAX,
};

#[test]
fn live_metal_chooses_once_and_keeps_the_selected_diagnostic() -> anyhow::Result<()> {
    if !cfg!(feature = "standard") || !MetalRuntime::is_available(&KernelCache::default_dir()?) {
        anyhow::ensure!(
            std::env::var("LAMINAR_REQUIRE_METAL").as_deref() != Ok("1"),
            "Metal required"
        );
        return Ok(());
    }
    let src = postfix_pair();
    let cpu = HostExecutable::compile(&HostProgram::parse(&src, "main")?)?;
    let gpu = HostExecutable::compile(&HostProgram::parse(&src, "metal")?)?;
    assert!(gpu.uses_bounded_metal_plan());
    let placement = IntegerPlacement::new(&cpu, &gpu)?;
    let reversed = IntegerPlacement::new(&gpu, &cpu)?;
    let tie = [Some(ZERO); 2];
    assert_eq!(placement.choose(0, tie)?.device, Device::Cpu);
    assert_eq!(reversed.choose(1, tie)?.device, Device::Gpu(0));
    assert_eq!(
        placement.choose(1, [None, Some(ZERO)])?.device,
        Device::Gpu(0)
    );
    assert!(placement.choose(0, [None; 2]).is_err());
    let tiny = Some(IntegerCosts {
        max_bytes: 0,
        ..ZERO
    });
    assert!(placement.choose(1, [tiny; 2]).is_err());
    assert!(placement.choose(usize::MAX, tie).is_err());
    let costs = [
        Some(IntegerCosts {
            compute_ns_per_element: 25,
            ..ZERO
        }),
        Some(IntegerCosts {
            startup_ns: 100,
            transfer_ns_per_byte: 1,
            ..ZERO
        }),
    ];
    for pad in [0, 256, 65536] {
        let mut bytes = vec![b' '; pad];
        bytes.extend_from_slice(b"2 3 +");
        let input = U8(bytes);
        let (choice, result) = placement.run(&input, &[], costs)?;
        assert_eq!(choice, placement.choose(input.len(), costs)?);
        assert_eq!(
            choice.device,
            if pad == 0 {
                Device::Cpu
            } else {
                Device::Gpu(0)
            }
        );
        assert_eq!(result, U32(vec![2, 3, 10]));
        assert_eq!(result, cpu.run_integer(&input, &[])?);
        assert_eq!(result, gpu.run_integer(&input, &[])?);
    }
    let err = reversed.run(&U8(b" 2  +".to_vec()), &[], tie).unwrap_err();
    assert_eq!(
        err.downcast_ref::<PlacementChoice>().unwrap().device,
        Device::Gpu(0)
    );
    assert_eq!(
        err.downcast_ref::<IntegerDiagnostic>().unwrap().source_byte,
        Some(4)
    );
    let input = U8(b"1".to_vec());
    assert_eq!(reversed.run(&input, &[], tie)?.1, U32(vec![1]));
    Ok(())
}
