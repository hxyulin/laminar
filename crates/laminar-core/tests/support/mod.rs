use std::collections::BTreeMap;

use laminar_core::dsl;

/// Check all five source emitters enabled for this build. The frontend and
/// evaluator tests also run when no source emitter is linked.
pub fn emit_enabled_backends(kernel: &dsl::BlockKernel) -> BTreeMap<&'static str, String> {
    let sources: BTreeMap<&str, String> = BTreeMap::from([
        #[cfg(feature = "backend-cuda")]
        {
            let mut src = String::new();
            dsl::emit_block_kernel_cuda(&mut src, kernel, false, kernel.pdl.enabled);
            ("cuda", src)
        },
        #[cfg(feature = "backend-rocm")]
        {
            let mut src = String::new();
            dsl::emit_block_rocm::emit_block_kernel_rocm(&mut src, kernel);
            ("rocm", src)
        },
        #[cfg(feature = "backend-metal")]
        {
            let mut src = String::new();
            dsl::emit_block_kernel_metal(&mut src, kernel);
            ("metal", src)
        },
        #[cfg(feature = "backend-vulkan")]
        {
            let mut src = String::new();
            dsl::emit_block_kernel_vulkan(&mut src, kernel);
            ("vulkan", src)
        },
        #[cfg(feature = "backend-cpu-cpp")]
        {
            let mut src = String::new();
            dsl::emit_block_kernel_cpu(&mut src, kernel, ["1u", "1u", "1u"]);
            ("cpu", src)
        },
    ]);
    for (backend, enabled) in [
        ("cuda", cfg!(feature = "backend-cuda")),
        ("rocm", cfg!(feature = "backend-rocm")),
        ("metal", cfg!(feature = "backend-metal")),
        ("vulkan", cfg!(feature = "backend-vulkan")),
        ("cpu", cfg!(feature = "backend-cpu-cpp")),
    ] {
        assert_eq!(sources.contains_key(backend), enabled, "{backend}");
        if enabled {
            let marker = if backend == "vulkan" {
                "layout(local_size_x"
            } else {
                &kernel.name
            };
            assert!(
                sources[backend].contains(marker),
                "{backend} source for {} is missing {marker}",
                kernel.name
            );
        }
    }
    sources
}
