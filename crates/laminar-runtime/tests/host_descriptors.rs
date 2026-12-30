//! Compare structured descriptors and their tile epilogues with the Rust frontend.

use std::cell::RefCell;

use laminar_core::lang::{
    lexer::tokenize,
    parser::{
        DescriptorRequest,
        DescriptorRequest::{Attention, Contract, Moe, Scan, TiledGemm, Utility},
        Frontend, parse_module_unresolved, parse_module_unresolved_with_frontend,
    },
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
use parser_support::{PARSER, compile};

fn compare(
    parser: &WordExecutable,
    src: &str,
    valid: bool,
    descriptors: &[DescriptorRequest],
    tiles: &[&str],
) {
    let file = Some("descriptors.lam");
    let expected = parse_module_unresolved(src, file);
    assert_eq!(expected.is_ok(), valid, "{src}: {expected:?}");
    let requests = RefCell::new(Vec::new());
    let containers = RefCell::new(Vec::new());
    let actual = parse_module_unresolved_with_frontend(
        src,
        file,
        Frontend {
            descriptors: Some(&|tokens, request| {
                requests.borrow_mut().push(request);
                parser.parse_descriptor(tokens, request)
            }),
            tiles: Some(&|tokens, container| {
                containers.borrow_mut().push(container.to_owned());
                parser.parse_tile(tokens, container)
            }),
            ..Frontend::new(&tokenize)
        },
    );
    assert_eq!(actual, expected, "{src}");
    assert_eq!(requests.into_inner(), descriptors, "{src}");
    assert_eq!(containers.into_inner(), tiles, "{src}");
}

#[test]
fn descriptors_preserve_encodings_aliases_defaults_and_following_members() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    compare(
        &parser,
        r"
        kernel dense() {
            contract dense_gemv(m=8, k=32, weight=BlockQuant<NVFP4,16,>, act=f16, out=bf16,);
            schedule { threads: 64 }
        }
        kernel grouped() {
            contract grouped_moe_absvq_w1(hidden=16, intermediate=8, top_k=2, variant=absvq_4d256) {}
        }
        kernel gemm() {
            tiled_gemm(m=16, n=32, k=64, tile=(8,16,32,), weight=BlockQuant<MXFP8>,
                trans_a=true, trans_b=false, stages=3, swizzle=xor_128b, output_fusion=lm_head);
        }
        kernel attend() {
            attention_desc(op=gqa_attn, kv_enc=BlockQuant<NVFP4>, mask=causal,
                pos_enc=rope_interleaved, head_dim=64, qk_norm=one_plus_w, num_q_heads=16,
                num_kv_heads=2, batch_mode=batched_indirect, output_gate=sigmoid_gate);
        }
        kernel embed() {
            utility_desc(op=embed_quant, in_enc=BlockQuant<MXFP8,32>, out_enc=bf16,);
            tune { n in [1,2] default 2; }
        }
        kernel route() {
            moe_desc(op=router_topk, router_mode=softmax, weight_enc=nvfp4_pe, act=bf16,
                out_enc=f32, top_k=2, num_experts=8, batch_mode=grouped, activation=swiglu);
        }
        ",
        true,
        &[Contract, Contract, TiledGemm, Attention, Utility, Moe],
        &["contract", "contract", "tiled_gemm"],
    );
    Ok(())
}

#[test]
fn scan_modes_distinguish_optional_arguments_from_buffer_names() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for mode in [
        "parallel",
        "parallel(16)",
        "batch_indirect",
        "batch_indirect(x)",
        "batch_verify_indirect(y)",
        "sequential",
    ] {
        let src = format!(
            "kernel scan_op() {{ scan causal_conv1d(input=parallel, channels=rows,
             weight=batch_indirect, state_enc=BlockQuant<NVFP4>, mode={mode},)
             {{ epilogue {{ relu(acc) }} }} }}"
        );
        compare(&parser, &src, true, &[Scan], &["scan"]);
    }
    Ok(())
}

#[test]
fn nested_tile_calls_preserve_index_conditions_and_scalar_scope() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    compare(
        &parser,
        r"
        kernel dense(param scale: f32, param acc: f32) {
            contract dense_gemv(m=8,k=64,weight=f16) {
                epilogue {
                    -fma(abs(acc), scale, round_to(bf16, load_scalar_or(bias, row, -1.5)))
                    + load_ptr_tile(BlockQuant<NVFP4,16>, load_idx(ptrs, group),
                        select_idx(non_null(ids) || row >= 1 && group != 0,
                            load_ptr_idx(u32, base, -(elem + 2) * stride % 8),
                            grid_rows * row + grid_groups / 2))
                    - load_tile(x, -2 + elem) * load_scalar(y, group) / 3;
                }
            }
        }
        kernel gemm() {
            tiled_gemm(m=8,n=8,k=32,weight=f32) {
                epilogue {
                    rms_norm_mode(softmax_norm(acc), min(outer_scale, 2), reduce_sum(acc),
                        select(float_idx(row), (acc + 1) * 2, --acc))
                }
            }
        }
        ",
        true,
        &[Contract, TiledGemm],
        &["contract", "tiled_gemm"],
    );
    Ok(())
}

#[test]
fn expansions_substitute_descriptor_and_epilogue_arguments() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let src = r"
        kernel project<T: dtype, comptime N: u32>() {
            tiled_gemm(m=16, n=N, k=32, weight=T, tile=(8,N,16)) {
                epilogue { round_to(T, acc + N) }
            }
        }
        export project<f16,8> as small;
        export project<bf16,16> as large;
    ";
    for (source, valid) in [
        (src.to_owned(), true),
        (src.replace("bf16,16", "bf16,2147483648"), false),
    ] {
        compare(
            &parser,
            &source,
            valid,
            &[TiledGemm, TiledGemm],
            &["tiled_gemm", "tiled_gemm"],
        );
    }
    Ok(())
}

#[test]
fn descriptor_and_tile_lookahead_cross_the_first_window() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    // The first 16 tokens end at BlockQuant and relu respectively.
    let src = r"
        kernel attend() {
            attention_desc(op=gqa_attn, mask=causal, qk_norm=none, kv_enc=BlockQuant<NVFP4>);
        }
        kernel gemm() {
            tiled_gemm(m=8,n=8,k=32,weight=f32) {
                epilogue { acc + acc + acc + acc + acc + acc + relu(acc) }
            }
        }
    ";
    compare(&parser, src, true, &[Attention, TiledGemm], &["tiled_gemm"]);
    for (prefix, request) in [
        ("contract", Contract),
        ("tiled_gemm(tile=(8,4,", TiledGemm),
        ("scan delta_rule(mode=parallel(", Scan),
        ("utility_desc(op=argmax,in_enc=BlockQuant<", Utility),
    ] {
        let truncated = format!("kernel k() {{ {prefix}");
        compare(&parser, &truncated, false, &[request], &[]);
    }
    for suffix in [
        "",
        "{ epilogue {",
        "{ epilogue { round_to(",
        "{ epilogue { acc; }",
    ] {
        let truncated = format!("kernel k() {{ scan delta_rule(input=x,channels=c) {suffix}");
        compare(&parser, &truncated, false, &[Scan], &["scan"]);
    }
    Ok(())
}

#[test]
fn descriptor_errors_preserve_the_first_diagnostic_and_span() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for (request, member) in [
        (Contract, "contract"),
        (Contract, "contract bogus(m=3, m=4, ?"),
        (Contract, "contract dense_gemv(m=1, k=2)"),
        (Contract, "contract dense_gemv(weight=BlockQuant<unknown, ?"),
        (Contract, "contract dense_gemv(weight=BlockQuant<NVFP4,7, ?"),
        (TiledGemm, "tiled_gemm(tile=(8, 4), ?"),
        (TiledGemm, "tiled_gemm(tile=(8, 4294967296, ?"),
        (TiledGemm, "tiled_gemm(bm=1, tile=(8,4,2), ?"),
        (TiledGemm, "tiled_gemm(trans_a=maybe, ?"),
        (Scan, "scan missing"),
        (Scan, "scan delta_rule(mode=parallel(4294967296, ?"),
        (Scan, "scan causal_conv1d(mode=batch_indirect(z), ?"),
        (Scan, "scan causal_conv1d(mode=parallel(), ?"),
        (Scan, "scan linear_recurrence(input=1, ?"),
        (Attention, "attention_desc(op=unknown, ?"),
        (Attention, "attention_desc(op=gqa_attn)"),
        (Attention, "attention_desc(mask=causal);"),
        (Utility, "utility_desc(op argmax);"),
        (Utility, "utility_desc(op=argmax out_enc=bf16);"),
        (
            Utility,
            "utility_desc(op=argmax, in_enc=BlockQuant<NVFP4,);",
        ),
        (Moe, "moe_desc(weight=BlockQuant<NVFP4>);"),
        (Moe, "moe_desc(router=softmax, router_mode=group_topk, ?"),
        (Moe, "moe_desc(unknown=,"),
        (Moe, "moe_desc(op="),
    ] {
        let src = format!("kernel broken() {{\n /* π */ {member} }}");
        compare(&parser, &src, false, &[request], &[]);
    }
    Ok(())
}

#[test]
fn tile_diagnostics_keep_container_context_and_prior_numeric_errors() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    for tail in [
        "",
        "{ unknown {} }",
        "{ epilogue { acc } epilogue ? }",
        "{ epilogue { 2147483648 + } }",
        "{ epilogue { float_idx(9223372036854775808 + ) } }",
        "{ epilogue { round_to(BlockQuant<unknown>, ?) } }",
        "{ epilogue { round_to(f16, acc) + round_to(BlockQuant<NVFP4, ?) } }",
        "{ epilogue { round_to(bad, acc) + round_to(?, acc) } }",
        "{ epilogue { load_ptr_tile(BlockQuant<NVFP4,7, ?) } }",
        "{ epilogue { load_scalar(1, row) } }",
        "{ epilogue { load_tile(x, select_idx(row, 1, 2)) } }",
        "{ epilogue { float_idx(non_null(x)) } }",
        "{ epilogue { bad(2147483648) } }",
        "{ epilogue { fma(acc, 2) } }",
        "{ epilogue { acc + (2 * 3; } }",
    ] {
        let src = format!("kernel k() {{ contract dense_gemv(m=8,k=32,weight=f16) {tail} }}");
        compare(&parser, &src, false, &[Contract], &["contract"]);
    }
    // Unlike contract, scan and tiled_gemm parse the epilogue before checking required fields.
    for (request, prefix, container) in [
        (Scan, "scan delta_rule()", "scan"),
        (TiledGemm, "tiled_gemm()", "tiled_gemm"),
    ] {
        let src = format!("kernel k() {{ {prefix} {{ epilogue {{ + }} }} }}");
        compare(&parser, &src, false, &[request], &[container]);
    }
    Ok(())
}
