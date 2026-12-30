//! A shader with an empty entry point can still pass the Vulkan ABI checks.
#![cfg(feature = "backend-vulkan")]

use laminar_core::dsl::{emit_vulkan, stdlib::embedded_program, verify_emitted_abi};

#[test]
fn trellis_csr_exports_write_their_outputs() -> anyhow::Result<()> {
    for (family, widths) in [("qtip_v2", 3..=7), ("t16", 2..=8)] {
        for bits in widths {
            for (operation, output, counts) in [
                ("gate_up_swiglu", "expert_hidden", (11, 28)),
                ("w2_combine", "latent_out", (10, 24)),
            ] {
                let name = format!("laminar_moe_{family}_k{bits}_{operation}_csr");
                let program = embedded_program(&name).unwrap_or_else(|| panic!("missing {name}"));
                let abi = program.kernel_abi().expect("canonical MoE ABI");
                assert_eq!(abi.vulkan_binding_and_push_counts(), counts, "{name}");
                let shader = emit_vulkan(&program)?;
                let report = verify_emitted_abi(&program, &shader);
                assert!(report.passed, "{name}: {:?}", report.hazards);

                // Skip the buffer declarations and helper functions. The entry point must
                // visit the CSR rows and assign to the stage's output buffer.
                let (_, body) = shader.source.split_once("void main()").expect("GLSL entry");
                assert!(body.contains("csr_offsets"), "{name} ignores CSR rows");
                assert!(
                    body.split(';').any(|statement| {
                        statement.split_once(output).is_some_and(|(_, tail)| {
                            tail.trim_start().starts_with('[') && tail.contains('=')
                        })
                    }),
                    "{name} does not write {output}"
                );
            }
        }
    }
    Ok(())
}
