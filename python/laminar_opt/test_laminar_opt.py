"""Unit tests for `laminar_opt` (runnable locally on macOS with stdlib unittest)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from laminar_opt.codegen import EMITTERS, KERNEL_SPECS, emit_kernel
from laminar_opt.jit import (
    build_siphon_bench_cmd,
    default_jit_dir,
    deploy_override,
    dsl_eval,
    eval_override,
    find_laminar_bin,
    normalize_dsl_arch,
    parse_jit_override_logs,
    sha256_bytes,
)
from laminar_opt.oracle import (
    parse_bench_output,
    parse_nsys_kernels,
    parse_pdl_audit,
    parse_ptxas,
)
from laminar_opt.probe import HardwareProfile, compute_cap_to_arch, estimate_peak_bw, resolve_tier
from laminar_opt.tuner import (
    ProfileCandidate,
    append_result,
    cache_path,
    candidates_from_solve_result,
    estimate_vram_and_ctx,
    generate_tier_candidates,
    list_cached_profiles,
    load_profile,
    pareto_frontier,
    save_profile,
    solve_with_laminar,
    tune_profile,
)


def _rtx5090() -> HardwareProfile:
    return HardwareProfile(
        host="hxyulin_talos", os_name="linux", arch="x86_64", backend="cuda",
        gpu_name="NVIDIA GeForce RTX 5090", compute_cap="sm_120a", sm_count=170,
        vram_gib=31.84, peak_bw_gbs=1792.0, cpu_model="AMD Ryzen 9 9950X3D",
        cpu_cores=32, cpu_simd="avx512bf16", ram_total_gib=125.0, ram_avail_gib=110.0,
        cluster16=True,
    )


def _rtx4090() -> HardwareProfile:
    return HardwareProfile(
        host="ada-box", os_name="linux", arch="x86_64", backend="cuda",
        gpu_name="NVIDIA GeForce RTX 4090", compute_cap="sm_89", sm_count=128,
        vram_gib=24.0, peak_bw_gbs=1008.0, cpu_model="Intel i9-14900K",
        cpu_cores=24, cpu_simd="avx2", ram_total_gib=64.0, ram_avail_gib=50.0,
        cluster16=False,
    )


class TestProbe(unittest.TestCase):
    def test_fingerprints_and_tiers(self) -> None:
        hw5090 = _rtx5090()
        self.assertEqual(resolve_tier(hw5090, "auto").name, "32gb")
        self.assertEqual(hw5090.fingerprint(), "sm120a_32gb_avx512bf16")
        self.assertEqual(hw5090.fingerprint("16gb"), "sm120a_16gb_avx512bf16")

        hw4090 = _rtx4090()
        self.assertEqual(resolve_tier(hw4090, "auto").name, "24gb")
        self.assertEqual(hw4090.fingerprint(), "sm89_24gb_avx2")
        self.assertEqual(resolve_tier(hw4090, "16gb").usable_vram_gib, 15.2)

    def test_compute_cap_and_bw(self) -> None:
        self.assertEqual(compute_cap_to_arch("12.0"), "sm_120a")
        self.assertEqual(compute_cap_to_arch("8.9"), "sm_89")
        self.assertEqual(compute_cap_to_arch("9.0"), "sm_90a")
        self.assertEqual(estimate_peak_bw("NVIDIA GeForce RTX 5090"), 1792.0)
        self.assertEqual(estimate_peak_bw("NVIDIA GeForce RTX 4090"), 1008.0)
        self.assertGreater(estimate_peak_bw("Unknown GPU", bus_bits=256, mem_khz=10000000), 600.0)


class TestOracleParsers(unittest.TestCase):
    def test_ptxas_zero_spill_and_spill_detection(self) -> None:
        sample = """
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'siphon_opt_nvfp4_gemv' for 'sm_120a'
ptxas info    : Function properties for siphon_opt_nvfp4_gemv
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 42 registers, used 1 barriers, 16384 bytes smem
ptxas info    : Compiling entry function 'bad_kernel' for 'sm_120a'
ptxas info    : Function properties for bad_kernel
    64 bytes stack frame, 16 bytes spill stores, 24 bytes spill loads
ptxas info    : Used 96 registers, used 0 barriers, 4096 bytes smem
"""
        recs = parse_ptxas(sample)
        self.assertEqual(len(recs), 2)
        self.assertEqual((recs[0].name, recs[0].registers, recs[0].smem_bytes, recs[0].stack_bytes),
                         ("siphon_opt_nvfp4_gemv", 42, 16384, 0))
        self.assertEqual((recs[1].name, recs[1].stack_bytes, recs[1].spill_stores, recs[1].spill_loads),
                         ("bad_kernel", 64, 16, 24))

    def test_pdl_audit_parser(self) -> None:
        ok_out = "ok   qwen4.cu:qwen4_hc_mix: 2 loads before the wait\n\n12 kernel(s) checked, 0 kernel(s) failed\n"
        r_ok = parse_pdl_audit(ok_out, 0)
        self.assertTrue(r_ok.ok)
        self.assertEqual((r_ok.checked, r_ok.failed), (12, 0))

        fail_out = "FAIL qwen4.cu:qwen4_bad_k: 1 loads before the wait\n\n12 kernel(s) checked, 1 kernel(s) failed\n"
        r_fail = parse_pdl_audit(fail_out, 1)
        self.assertFalse(r_fail.ok)
        self.assertEqual(r_fail.failed_kernels, ["qwen4.cu:qwen4_bad_k"])

    def test_bench_output_parser(self) -> None:
        siphon_out = """
loaded Qwen4-35B-A3B [nvfp4+nvfp4-dense+lm-head-nvfp4, ple=pinned] in 4.12s | VRAM free 10.20/31.84 GiB (pool used 21.10 GiB)
allocated model state (cap=4096, kv=fp8, gdn=fp16, idx=bf16) | VRAM free 9.84/31.84 GiB (pool used 21.45 GiB)
prefill 17 tokens in 34.00 ms (500.0 tok/s) -> first token 42
GREEDY PARITY OK: 100% bit-exact match across all 32 tokens!
decode 30 steps in 90.91 ms (330.0 tok/s, 3.03 ms/tok)
SIPHON_OPT_RSS_KB=12582912
"""
        m = parse_bench_output(siphon_out, active_weight_gb=1.85, peak_bw_gbs=1792.0)
        self.assertTrue(m.ok)
        self.assertAlmostEqual(m.tok_s, 330.0)
        self.assertAlmostEqual(m.ms_per_tok, 3.03)
        self.assertAlmostEqual(m.prefill_tok_s, 500.0)
        self.assertAlmostEqual(m.vram_used_gib, 22.0, places=2)
        self.assertAlmostEqual(m.peak_rss_gib, 12.0, places=2)
        self.assertTrue(m.parity_ok)
        self.assertGreater(m.pct_hbm_bw, 30.0)

        batch_out = "batch decode B=16: 30 steps (480 toks) in 320.00 ms (1500.0 tok/s total, 93.8 tok/s/stream, 10.67 ms/step)"
        mb = parse_bench_output(batch_out)
        self.assertTrue(mb.ok)
        self.assertAlmostEqual(mb.tok_s, 1500.0)
        self.assertAlmostEqual(mb.tok_s_per_stream, 93.8)

        micro_out = 'BENCH_JSON={"us":95.20,"gb_s":1586.40,"max_err":0.00012,"parity_ok":true}\n'
        mm = parse_bench_output(micro_out, peak_bw_gbs=1792.0)
        self.assertTrue(mm.ok)
        self.assertAlmostEqual(mm.achieved_bw_gbs, 1586.4)
        self.assertAlmostEqual(mm.pct_hbm_bw, 88.53, places=2)

    def test_nsys_parser(self) -> None:
        sample = """
 Time (%)  Total Time (ns)  Instances   Avg (ns)  Name
 --------  ---------------  ---------  ---------  ----
     42.5       12,345,678        120   102880.6  qwen4_experts_gate_up_nvfp4_decode
     21.3        6,123,456        120    51028.8  qwen4_experts_down_combine_nvfp4_decode
"""
        rows = parse_nsys_kernels(sample)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["name"], "qwen4_experts_gate_up_nvfp4_decode")
        self.assertAlmostEqual(rows[0]["time_pct"], 42.5)


class TestCodegen(unittest.TestCase):
    def test_all_backends_emit(self) -> None:
        for backend in EMITTERS:
            em = emit_kernel("nvfp4_gemv_decode", backend=backend, overrides={"BLOCK_SIZE": 256, "UNROLL": 4})
            self.assertEqual(em.backend, backend)
            self.assertIn("siphon_opt_nvfp4_gemv", em.source)
            self.assertTrue(em.file_ext.startswith("."))

        patch = emit_kernel("qwen4_decode_knobs", backend="cuda", overrides={"CTA_COUNT": 170})
        self.assertIn('#include "crates/siphon-cuda/src/ops/qwen4/qwen4.cu"', patch.source)
        self.assertIn("#define SIPHON_OPT_CTA_COUNT 170", patch.source)

    def test_vulkan_glsl_emitter_subgroup_and_coopmat(self) -> None:
        from laminar_opt.cli import main as cli_main

        em_sub = emit_kernel(
            "nvfp4_gemv_decode",
            backend="vulkan",
            overrides={"BLOCK_SIZE": 256, "ROWS_PER_WARP": 2, "SUBGROUP_SIZE": 16},
        )
        self.assertEqual(em_sub.backend, "vulkan")
        self.assertEqual(em_sub.file_ext, ".comp")
        self.assertIn("#version 460", em_sub.source)
        self.assertIn("GL_KHR_shader_subgroup_arithmetic", em_sub.source)
        self.assertIn("subgroupAdd(", em_sub.source)
        self.assertNotIn("GL_KHR_cooperative_matrix", em_sub.source)
        self.assertEqual(em_sub.launch_config["subgroup_size"], 16)
        self.assertFalse(em_sub.launch_config["use_coopmat"])

        em_cm = emit_kernel(
            "nvfp4_gemv_decode",
            backend="vulkan",
            overrides={"BLOCK_SIZE": 256, "SUBGROUP_SIZE": 16, "USE_COOPMAT": 1},
        )
        self.assertIn("GL_KHR_cooperative_matrix", em_cm.source)
        self.assertIn("coopMatMulAdd", em_cm.source)
        self.assertTrue(em_cm.launch_config["use_coopmat"])

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "gemv.comp"
            rc = cli_main([
                "codegen",
                "--spec", "nvfp4_gemv_decode",
                "--backend", "vulkan",
                "--param", "SUBGROUP_SIZE=16",
                "--param", "USE_COOPMAT=1",
                "--out", str(out_path),
            ])
            self.assertEqual(rc, 0)
            written = out_path.read_text()
            self.assertIn("#version 460", written)
            self.assertIn("GL_KHR_cooperative_matrix", written)


class TestTunerAndCache(unittest.TestCase):
    def test_vram_tier_pruning_and_candidates(self) -> None:
        hw = _rtx5090()
        for tier_name in ("32gb", "24gb", "16gb"):
            tier = resolve_tier(hw, tier_name)
            cands = generate_tier_candidates(tier, hw)
            self.assertGreaterEqual(len(cands), 3)
            for c in cands:
                est_vram, max_ctx = estimate_vram_and_ctx(c, tier)
                self.assertLessEqual(est_vram, tier.usable_vram_gib)
                self.assertGreater(max_ctx, 0)
            if tier_name == "16gb":
                self.assertTrue(any(c.offload_experts_mode == "cpu-simd" for c in cands))
                self.assertTrue(all(c.offload_experts >= 10 for c in cands))
        # Verify AVX2 host (e.g. RTX 4090 + Ryzen 9 5950X) also unlocks cpu-simd candidates.
        hw_avx2 = _rtx4090()
        cands_16_avx2 = generate_tier_candidates(resolve_tier(hw_avx2, "16gb"), hw_avx2)
        self.assertTrue(any(c.offload_experts_mode == "cpu-simd" for c in cands_16_avx2))

    def test_pareto_frontier(self) -> None:
        pts = [
            {"id": "a", "tok_s": 300.0, "vram_used_gib": 22.0, "max_ctx": 65536},
            {"id": "b", "tok_s": 280.0, "vram_used_gib": 23.0, "max_ctx": 32768},  # dominated by a
            {"id": "c", "tok_s": 180.0, "vram_used_gib": 14.0, "max_ctx": 131072},  # lower VRAM + higher ctx
        ]
        front = pareto_frontier(pts, maximize=("tok_s", "max_ctx"), minimize=("vram_used_gib",))
        ids = {p["id"] for p in front}
        self.assertEqual(ids, {"a", "c"})
        self.assertEqual(pts[1]["pareto_rank"], 1)

    def test_cache_and_archive_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "cache"
            cp = cache_path("sm120a_16gb_avx512bf16", "/models/qwen4-35b-a3b-nvfp4", "16gb", cache_dir=cdir)
            save_profile(cp, {"tier": "16gb", "winner": {"tok_s": 120.5}})
            self.assertEqual(load_profile(cp)["winner"]["tok_s"], 120.5)
            self.assertEqual(len(list_cached_profiles(cdir)), 1)

            arch = Path(tmp) / "results.jsonl"
            append_result(arch, {"trial": 0, "ok": True})
            append_result(arch, {"trial": 1, "ok": False})
            lines = [json.loads(x) for x in arch.read_text().splitlines()]
            self.assertEqual(len(lines), 2)

    def test_tune_profile_dry_run(self) -> None:
        hw = _rtx5090()
        res = tune_profile(model_path="/models/qwen4-35b-a3b-nvfp4", hw=hw, tier_name="16gb", dry_run=True)
        self.assertEqual(res["tier"], "16gb")
        self.assertGreater(len(res["trials"]), 0)
        self.assertIn("--offload-experts", res["trials"][0]["serve_cmd"])

    def test_laminar_solve_hook_and_python_fallback(self) -> None:
        hw = _rtx5090()
        tier16 = resolve_tier(hw, "16gb")

        fake_solve = {
            "candidates": [
                {
                    "weights_format": "nvfp4-all",
                    "lm_head_format": "nvfp4",
                    "kv_mode": "nvfp4-host",
                    "gdn_state": "fp8",
                    "indexer": "fp8",
                    "ple_mode": "mmap",
                    "mtp": False,
                    "offload_layers": 14,
                    "cpu_simd_layers": 9,
                    "gpu_uva_layers": 5,
                    "hot_expert_vram_fraction": 0.0,
                },
                {
                    "weights_format": "nvfp4-all",
                    "lm_head_format": "nvfp4",
                    "kv_mode": "nvfp4-host",
                    "gdn_state": "fp8",
                    "indexer": "fp8",
                    "ple_mode": "mmap",
                    "mtp": False,
                    "offload_layers": 14,
                    "cpu_simd_layers": 14,
                    "gpu_uva_layers": 0,
                    "hot_expert_vram_fraction": 0.0,
                },
                {
                    "weights_format": "nvfp4",
                    "lm_head_format": "nvfp4",
                    "kv_mode": "nvfp4-host",
                    "gdn_state": "fp8",
                    "indexer": "fp8",
                    "ple_mode": "mmap",
                    "mtp": False,
                    "offload_layers": 14,
                    "cpu_simd_layers": 0,
                    "gpu_uva_layers": 14,
                    "hot_expert_vram_fraction": 0.0,
                },
            ]
        }
        mapped = candidates_from_solve_result(fake_solve, batch=1, capacity=4096)
        self.assertEqual(len(mapped), 3)
        self.assertEqual(mapped[0].offload_experts_mode, "dual-bus")
        self.assertEqual(mapped[1].offload_experts_mode, "cpu-simd")
        self.assertEqual(mapped[2].offload_experts_mode, "gpu-uva")

        fake_cp = mock.Mock(returncode=0, stdout=json.dumps(fake_solve), stderr="")
        with (
            mock.patch("laminar_opt.tuner._resolve_existing_laminar_bin", return_value="/fake/laminar"),
            mock.patch("laminar_opt.tuner.subprocess.run", return_value=fake_cp) as m_run,
        ):
            solved = solve_with_laminar(tier=tier16, hw=hw, allow_dual_bus=True)
            self.assertIsNotNone(solved)
            cands = generate_tier_candidates(tier16, hw, allow_dual_bus=True)
            self.assertEqual(cands[0].offload_experts_mode, "dual-bus")
            self.assertGreaterEqual(m_run.call_count, 2)

        # Missing binary falls back cleanly to pure-Python heuristic.
        with mock.patch("laminar_opt.tuner._resolve_existing_laminar_bin", return_value=None):
            self.assertIsNone(solve_with_laminar(tier=tier16, hw=hw))
            fb = generate_tier_candidates(tier16, hw)
            self.assertGreaterEqual(len(fb), 3)
            self.assertTrue(any(c.offload_experts_mode == "cpu-simd" for c in fb))


class TestJitOverrides(unittest.TestCase):
    def test_deploy_nvrtc_override_local_and_manifest_upsert(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_cu = Path(tmp) / "src.cu"
            src_code = 'extern "C" __global__ void qwen4_rms_norm_1p() {}\n'
            src_cu.write_text(src_code)
            out_dir = Path(tmp) / "jit"

            res1 = deploy_override(
                fn_name="qwen4_rms_norm_1p",
                cu_path=src_cu,
                arch="sm_120a",
                mode="nvrtc",
                out_dir=out_dir,
                compile_opts=["--use_fast_math"],
                include_paths=["crates/siphon-cuda/src/ops/include"],
                max_dynamic_smem=32768,
            )
            self.assertTrue(res1["ok"])
            self.assertEqual(res1["format"], "cu")
            self.assertEqual(res1["source_sha256"], sha256_bytes(src_code.encode()))
            self.assertTrue((out_dir / "qwen4_rms_norm_1p.cu").is_file())

            # Deploy a second kernel from a KernelSpec and ensure manifest preserves the first entry.
            res2 = deploy_override(
                fn_name="siphon_opt_nvfp4_gemv",
                spec_name="nvfp4_gemv_decode",
                spec_params={"BLOCK_SIZE": 256},
                arch="sm_120a",
                mode="nvrtc",
                out_dir=out_dir,
            )
            self.assertTrue(res2["ok"])
            manifest = json.loads((out_dir / "manifest.json").read_text())
            self.assertEqual(manifest["schema_version"], 1)
            self.assertEqual(manifest["arch"], "sm_120a")
            self.assertIn("qwen4_rms_norm_1p", manifest["functions"])
            self.assertIn("siphon_opt_nvfp4_gemv", manifest["functions"])
            entry = manifest["functions"]["qwen4_rms_norm_1p"]
            self.assertEqual(entry["artifact"], "qwen4_rms_norm_1p.cu")
            self.assertEqual(entry["max_dynamic_smem"], 32768)
            self.assertEqual(entry["compile_opts"], ["--use_fast_math"])
            self.assertEqual(default_jit_dir("sm_120a").parts[-3:], ("siphon", "kernels", "sm_120a"))

    def test_parse_jit_logs_and_eval_override_mocked(self) -> None:
        sample_log = """
[siphon-jit] overriding function qwen4_rms_norm_1p from qwen4_rms_norm_1p.cu (nvrtc)
[siphon-jit] overriding function qwen4_embed_only from qwen4_embed_only.cu (nvrtc) [cache hit]
[siphon-jit] overriding module qwen4 from qwen4.cubin (cubin)
"""
        parsed = parse_jit_override_logs(sample_log)
        self.assertEqual(len(parsed), 3)
        self.assertEqual(parsed[0], {"kind": "function", "name": "qwen4_rms_norm_1p", "artifact": "qwen4_rms_norm_1p.cu", "mode": "nvrtc", "cache_hit": False})
        self.assertTrue(parsed[1]["cache_hit"])
        self.assertEqual(parsed[2]["kind"], "module")

        cmd = build_siphon_bench_cmd(
            siphon_bin="./target/release/siphon",
            model_path="/models/qwen4",
            steps=200,
            extra_args=["--no-mtp"],
        )
        self.assertIn("--check-parity", cmd)
        self.assertIn("--no-mtp", cmd)

        parity_cp = mock.Mock(
            returncode=0,
            stdout="",
            stderr="[siphon-jit] overriding function qwen4_rms_norm_1p from qwen4_rms_norm_1p.cu (nvrtc)\nGREEDY PARITY OK: 100% bit-exact\n",
        )
        base_cp = mock.Mock(
            returncode=0,
            stdout="Hello world!\ndecode 200 steps in 600.00 ms (333.3 tok/s, 3.00 ms/tok)\n",
            stderr="",
        )
        ov_cp = mock.Mock(
            returncode=0,
            stdout="Hello world!\ndecode 200 steps in 595.00 ms (336.1 tok/s, 2.98 ms/tok)\n",
            stderr="[siphon-jit] overriding function qwen4_rms_norm_1p from qwen4_rms_norm_1p.cu (nvrtc) [cache hit]\n",
        )
        with mock.patch("laminar_opt.jit.run_shell", side_effect=[parity_cp, base_cp, ov_cp]):
            ev = eval_override(model_path="/models/qwen4", jit_dir="/tmp/jit-test", steps=200)
        self.assertTrue(ev["ok"])
        self.assertTrue(ev["parity_ok"])
        self.assertTrue(ev["output_exact_match"])
        self.assertEqual(len(ev["overrides_loaded"]), 1)
        self.assertAlmostEqual(ev["tok_s_delta"], 2.8)
        self.assertGreater(ev["tok_s_pct_delta"], 0.0)

    def test_dsl_eval_mocked_pipeline(self) -> None:
        from laminar_opt.oracle import CompileAudit, KernelResource, PdlAudit

        self.assertEqual(find_laminar_bin("/custom/laminar"), "/custom/laminar")

        self.assertEqual(normalize_dsl_arch("cuda-sm120a"), ("cuda-sm120a", "sm_120a"))
        self.assertEqual(normalize_dsl_arch("sm_89"), ("cuda-sm89", "sm_89"))
        with self.assertRaises(ValueError):
            normalize_dsl_arch("metal")

        emitted_json = json.dumps({
            "program_name": "qwen4_experts_gate_up_nvfp4_decode",
            "entry_symbol": "qwen4_experts_gate_up_nvfp4_decode",
            "source": 'extern "C" __global__ void qwen4_experts_gate_up_nvfp4_decode() {}\n',
            "launch_grid": [1024, 1, 1],
            "launch_block": [128, 1, 1],
            "dynamic_smem_bytes": 0,
            "pdl_safe": True,
        })
        emit_cp = mock.Mock(returncode=0, stdout=emitted_json, stderr="")
        fake_comp = CompileAudit(
            ok=True,
            arch="sm_120a",
            kernels=[KernelResource(name="qwen4_experts_gate_up_nvfp4_decode", arch="sm_120a", registers=48)],
            max_regs=48,
            zero_spill=True,
        )
        fake_pdl = PdlAudit(ok=True, checked=1, failed=0)
        fake_eval = {"ok": True, "parity_ok": True, "output_exact_match": True, "tok_s_delta": 1.2}

        with tempfile.TemporaryDirectory() as tmp:
            jit_dir = Path(tmp) / "dsl_jit"
            with (
                mock.patch("laminar_opt.jit.run_shell", return_value=emit_cp) as m_run,
                mock.patch("laminar_opt.jit.gate_compile_ptxas", return_value=fake_comp),
                mock.patch("laminar_opt.jit.audit_pdl_source", return_value=fake_pdl),
                mock.patch("laminar_opt.jit.eval_override", return_value=fake_eval) as m_eval,
            ):
                res = dsl_eval(
                    preset="qwen4_experts_gate_up_nvfp4_decode",
                    arch="cuda-sm120a",
                    mode="nvrtc",
                    out_dir=jit_dir,
                    laminar_bin="laminar",
                    model_path="/models/qwen4-35b-a3b-nvfp4",
                )
            self.assertIn("laminar emit qwen4_experts_gate_up_nvfp4_decode", m_run.call_args.args[0])
            self.assertTrue(res["ok"])
            self.assertEqual(res["fn_name"], "qwen4_experts_gate_up_nvfp4_decode")
            self.assertTrue((jit_dir / "qwen4_experts_gate_up_nvfp4_decode.cu").is_file())
            self.assertTrue((jit_dir / "manifest.json").is_file())
            self.assertTrue(res["compile_audit"]["zero_spill"])
            self.assertTrue(res["pdl_audit"]["ok"])
            m_eval.assert_called_once()

            # Also verify `.lam` file input + `--kernel` selector works seamlessly.
            lam_file = Path(tmp) / "custom.lam"
            lam_file.write_text(
                'kernel custom_k { op moe_combine(hidden = 64, top_k = 4, weight = nvfp4); '
                'schedule { threads: 128, tile: (16, 1, 64) } }\n'
            )
            with (
                mock.patch("laminar_opt.jit.run_shell", return_value=emit_cp) as m_run2,
                mock.patch("laminar_opt.jit.gate_compile_ptxas", return_value=fake_comp),
                mock.patch("laminar_opt.jit.audit_pdl_source", return_value=fake_pdl),
            ):
                res_lam = dsl_eval(
                    preset=str(lam_file),
                    kernel_name="custom_k",
                    arch="cuda-sm120a",
                    mode="nvrtc",
                    out_dir=jit_dir,
                    laminar_bin="laminar",
                )
            self.assertTrue(res_lam["ok"])
            cmd_used = m_run2.call_args.args[0]
            self.assertIn(str(lam_file), cmd_used)
            self.assertIn("--kernel custom_k", cmd_used)


class TestDslBench(unittest.TestCase):
    def test_schedules_and_codegen_emitters(self) -> None:
        from laminar_opt.dsl_bench import (
            Nvfp4GemvSchedule,
            default_nvfp4_schedules,
            generate_bf16_mma_bench_cu,
            generate_fused_epilogue_bench_cu,
            generate_nvfp4_gemv_bench_cu,
            generate_nvfp4_gemv_nvrtc_kernel,
        )

        schedules = default_nvfp4_schedules()
        self.assertGreaterEqual(len(schedules), 8)
        self.assertTrue(any(s.mode == "baseline_scalar" for s in schedules))
        self.assertTrue(any(s.split_k > 1 for s in schedules))
        self.assertTrue(any(s.rows_per_warp > 1 for s in schedules))
        self.assertTrue(any(s.lanes_per_row == 16 for s in schedules))

        nvrtc_src = generate_nvfp4_gemv_nvrtc_kernel(
            Nvfp4GemvSchedule(name="win", mode="dsl_prmt_hfma2", block_threads=128, rows_per_warp=2),
            k_dim=4096,
        )
        self.assertNotIn("#include", nvrtc_src)
        self.assertIn("prmt.b32", nvrtc_src)
        self.assertIn("cvt.rn.f16x2.e4m3x2", nvrtc_src)
        self.assertIn("fma.rn.f16x2", nvrtc_src)
        self.assertIn("L2::evict_first", nvrtc_src)

        gemv_cu = generate_nvfp4_gemv_bench_cu(4096, 4096, schedules[:3])
        self.assertIn("e2m1x2_to_f16x2_sm89", gemv_cu)
        self.assertIn("__hfma2", gemv_cu)
        self.assertIn("l2_flush_kernel", gemv_cu)

        epi_cu = generate_fused_epilogue_bench_cu()
        self.assertIn("nvfp4_gemv_add_residual_fused", epi_cu)
        self.assertIn("nvfp4_swiglu_fused", epi_cu)

        mma_cu = generate_bf16_mma_bench_cu()
        self.assertIn("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", mma_cu)
        self.assertIn("cp.async.cg.shared.global", mma_cu)

    def test_parsers_health_and_winner_selection(self) -> None:
        from laminar_opt.dsl_bench import (
            parse_bench_json_lines,
            parse_nvidia_smi_health,
            parse_ptxas_output,
            select_best_nvfp4_record,
        )

        h_ok = parse_nvidia_smi_health("24117 MiB, 0 %\n", min_free_mib=2048)
        self.assertTrue(h_ok.ok)
        self.assertEqual((h_ok.free_mib, h_ok.util_pct), (24117, 0))

        h_low = parse_nvidia_smi_health("1024 MiB, 99 %\n", min_free_mib=2048)
        self.assertFalse(h_low.ok)
        self.assertEqual(h_low.free_mib, 1024)

        ptx_ok = parse_ptxas_output(
            "ptxas info : Compiling entry function 'k_ok' for 'sm_89'\n"
            "ptxas info : Function properties for k_ok\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info : Used 42 registers, used 0 barriers, 388 bytes cmem[0]\n",
            default_arch="sm_89",
        )
        self.assertTrue(ptx_ok.ok)
        self.assertTrue(ptx_ok.zero_spill)
        self.assertEqual(ptx_ok.max_regs, 42)

        ptx_spill = parse_ptxas_output(
            "ptxas info : Compiling entry function 'k_bad' for 'sm_89'\n"
            "ptxas info : Function properties for k_bad\n"
            "    8 bytes stack frame, 8 bytes spill stores, 4 bytes spill loads\n"
            "ptxas info : Used 64 registers\n",
            default_arch="sm_89",
        )
        self.assertFalse(ptx_spill.ok)
        self.assertEqual((ptx_spill.total_spill_stores, ptx_spill.total_spill_loads), (8, 4))

        stdout = "\n".join([
            'DSL_BENCH_JSON={"schedule":"fast_bad","gb_s":940.0,"parity_ok":false}',
            'DSL_BENCH_JSON={"schedule":"base","gb_s":620.0,"parity_ok":true}',
            'DSL_BENCH_JSON={"schedule":"dsl_win","gb_s":885.5,"parity_ok":true}',
        ])
        recs = parse_bench_json_lines(stdout)
        self.assertEqual(len(recs), 3)
        win = select_best_nvfp4_record(recs)
        self.assertIsNotNone(win)
        assert win is not None
        self.assertEqual(win["schedule"], "dsl_win")

    def test_audit_kernel_file_mocked(self) -> None:
        from laminar_opt.dsl_bench import audit_kernel_file

        with tempfile.TemporaryDirectory() as tmp:
            kfile = Path(tmp) / "emitted.cu"
            kfile.write_text('extern "C" __global__ void emitted_k(float* out) { out[0] = 1.0f; }\n')

            fake_cubin = {"ok": True, "ptxas": {"ok": True, "zero_spill": True}, "records": []}
            fake_nvrtc = {"ok": True, "nvrtc": {"ok": True, "compiler": "libnvrtc", "ptx_bytes": 1024}}
            with (
                mock.patch("laminar_opt.dsl_bench.compile_and_run_cu", return_value=fake_cubin) as m_cubin,
                mock.patch("laminar_opt.dsl_bench.check_nvrtc_compile", return_value=fake_nvrtc) as m_nvrtc,
            ):
                res = audit_kernel_file(kfile, arch="sm_89", ssh="herkules_rtx4090")
            self.assertTrue(res["ok"])
            self.assertFalse(res["has_main"])
            m_cubin.assert_called_once()
            m_nvrtc.assert_called_once()


class LamSweepTests(unittest.TestCase):
    def test_index_and_mutate_lam_attrs_and_schedule(self) -> None:
        from laminar_opt.lam_sweep import LamMutation, apply_lam_mutations, index_lam_kernels

        src = (
            '#[entry("qwen4_experts_down_combine_nvfp4_decode")]\n'
            '#[pdl(wait_after_preload = true, trigger = early_stage(0))]\n'
            '#[occupancy(min_blocks = 4, max_spills = 0)]\n'
            'kernel stdlib_down(\n'
            '    out out: bf16,\n'
            ') {\n'
            '    schedule {\n'
            '        threads: 128,\n'
            '        load: evict_first_l2,\n'
            '    }\n'
            '}\n'
        )
        spans = index_lam_kernels(src)
        self.assertIn("stdlib_down", spans)
        self.assertIn("qwen4_experts_down_combine_nvfp4_decode", spans)
        self.assertEqual(spans["stdlib_down"].entry_symbol, "qwen4_experts_down_combine_nvfp4_decode")

        out = apply_lam_mutations(
            src,
            [
                LamMutation(
                    target="qwen4_experts_down_combine_nvfp4_decode",
                    min_blocks=6,
                    max_regs=80,
                    pdl_trigger="before_epilogue",
                    schedule_overrides={"load": "streaming_l2"},
                )
            ],
        )
        self.assertIn("#[occupancy(min_blocks = 6, max_spills = 0, max_regs = 80)]", out)
        self.assertIn("#[pdl(wait_after_preload = true, trigger = before_epilogue)]", out)
        self.assertIn("load: streaming_l2,", out)

        cleared = apply_lam_mutations(
            out,
            [LamMutation(target="stdlib_down", min_blocks=5, clear_max_regs=True)],
        )
        self.assertIn("#[occupancy(min_blocks = 5, max_spills = 0)]", cleared)
        self.assertNotIn("max_regs", cleared)

    def test_extract_generated_ids(self) -> None:
        from laminar_opt.lam_sweep import extract_generated_ids

        self.assertEqual(
            extract_generated_ids("prefill 17\ngenerated_ids=760,1156,682\ndecode 58 steps"),
            "760,1156,682",
        )
        self.assertIsNone(extract_generated_ids("no ids here"))

    def test_load_native_tune_space_mocked_and_to_mutations(self) -> None:
        from laminar_opt.lam_sweep import (
            apply_lam_mutations,
            load_native_tune_space,
            tune_point_to_mutation,
        )

        fake_stdout = json.dumps(
            {
                "source": "stdlib/tunable_demo.lam",
                "target": {"id": "rtx4090", "arch": "cuda-sm89", "pdl_overlap": False},
                "kernels": [
                    {
                        "kernel_name": "tunable_nvfp4_gemv_k2048",
                        "entry_symbol": "tunable_nvfp4_gemv_k2048",
                        "op": "quant_gemv",
                        "has_tune_space": True,
                        "params": [
                            {"name": "min_blocks", "values": [2, 4], "default": 4},
                            {"name": "split_k", "values": [1, 2], "default": 1},
                            {"name": "use_pdl", "values": [False, True]},
                        ],
                        "constraints": ["(!use_pdl || target.pdl_overlap) && split_k * 16384 <= target.max_smem"],
                        "cartesian_size": 8,
                        "valid_count": 4,
                        "truncated": False,
                        "valid_points": [
                            {"min_blocks": 2, "split_k": 1, "use_pdl": False},
                            {"min_blocks": 2, "split_k": 2, "use_pdl": False},
                            {"min_blocks": 4, "split_k": 1, "use_pdl": False},
                            {"min_blocks": 4, "split_k": 2, "use_pdl": False},
                        ],
                    }
                ],
            }
        )
        fake_proc = mock.Mock(stdout=fake_stdout, stderr="", returncode=0)
        with mock.patch("laminar_opt.lam_sweep.subprocess.run", return_value=fake_proc) as m_run:
            space = load_native_tune_space(
                "stdlib/tunable_demo.lam",
                kernel="tunable_nvfp4_gemv_k2048",
                target="rtx4090",
                laminar_bin="/usr/bin/laminar",
            )
        m_run.assert_called_once()
        cmd = m_run.call_args.args[0]
        self.assertIn("inspect", cmd)
        self.assertIn("--tune-json", cmd)
        self.assertIn("rtx4090", cmd)
        self.assertEqual(space.target, "rtx4090")
        self.assertEqual(space.cartesian_size, 8)
        self.assertEqual(space.valid_count, 4)

        muts = space.to_mutations()
        self.assertEqual(len(muts), 4)
        self.assertEqual(muts[0].min_blocks, 2)
        self.assertIs(muts[0].pdl_enabled, False)
        self.assertEqual(muts[0].schedule_overrides, {"split_k": "1"})
        self.assertIn("pdl=0", muts[0].label())

        demo_src = (
            "#[pdl(wait_after_preload = true, trigger = early_stage(1))]\n"
            "#[occupancy(min_blocks = 4, max_spills = 0)]\n"
            "kernel tunable_nvfp4_gemv_k2048 {\n"
            "    schedule {\n"
            "        split_k: 1,\n"
            "    }\n"
            "}\n"
        )
        mut = tune_point_to_mutation(
            "tunable_nvfp4_gemv_k2048",
            {"min_blocks": 6, "split_k": 2, "use_pdl": False},
        )
        patched = apply_lam_mutations(demo_src, [mut])
        self.assertIn("#[occupancy(min_blocks = 6, max_spills = 0)]", patched)
        self.assertIn("enabled = false", patched)
        self.assertIn("split_k: 2,", patched)

    def test_load_native_tune_space_real_cli_if_built(self) -> None:
        from laminar_opt.lam_sweep import load_native_tune_space

        repo_root = Path(__file__).resolve().parents[2]
        lam_file = repo_root / "stdlib" / "tunable_demo.lam"
        candidates = [
            p
            for p in (
                repo_root / "target" / "release" / "laminar",
                repo_root / "target" / "debug" / "laminar",
            )
            if p.is_file()
        ]
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        exe = candidates[0] if candidates else None
        if exe is None or not lam_file.is_file():
            self.skipTest("laminar binary or stdlib/tunable_demo.lam not built yet")

        s5090 = load_native_tune_space(
            lam_file, kernel="tunable_nvfp4_gemv_k2048", target="rtx5090", laminar_bin=exe
        )
        s4090 = load_native_tune_space(
            lam_file, kernel="tunable_nvfp4_gemv_k2048", target="rtx4090", laminar_bin=exe
        )
        smetal = load_native_tune_space(
            lam_file, kernel="tunable_nvfp4_gemv_k2048", target="metal-m5-max", laminar_bin=exe
        )
        self.assertEqual(s5090.cartesian_size, 30)
        self.assertEqual(s5090.valid_count, 30)
        self.assertEqual(s4090.valid_count, 15)
        self.assertEqual(smetal.valid_count, 10)
        self.assertTrue(all(pt["use_pdl"] is False for pt in s4090.valid_points))
        self.assertTrue(all(pt["split_k"] <= 2 for pt in smetal.valid_points))


class SurrogateTests(unittest.TestCase):
    def test_surrogate_fit_predict_loocv_and_ucb_ranking(self) -> None:
        from laminar_opt.surrogate import SweepSurrogate, pairwise_ranking_accuracy, spearman_rank_corr

        # Synthetic realistic sweep log: optimal around min_blocks=4, split_k=2, use_pdl=True.
        def true_tok_s(mb: int, sk: int, pdl: bool) -> float:
            peak = 360.0
            pen_mb = 4.5 * ((mb - 4) ** 2)
            pen_sk = 12.0 * ((sk - 2) ** 2)
            pdl_bonus = 18.0 if pdl else 0.0
            return peak - pen_mb - pen_sk + pdl_bonus

        records = []
        for mb in (1, 2, 4, 6, 8):
            for sk in (1, 2, 4):
                for pdl in (False, True):
                    # Leave out (4, 2, True) and (6, 4, False) to test generalization & uncertainty.
                    if (mb, sk, pdl) in ((4, 2, True), (6, 4, False)):
                        continue
                    records.append(
                        {
                            "ok": True,
                            "mutations": [
                                {
                                    "target": "tunable_nvfp4_gemv_k2048",
                                    "min_blocks": mb,
                                    "pdl_enabled": pdl,
                                    "schedule_overrides": {"split_k": str(sk)},
                                }
                            ],
                            "decode_tok_s": true_tok_s(mb, sk, pdl),
                            "smem_bytes": sk * 16384,
                        }
                    )
        # Also include a failed record that must be ignored during fitting.
        records.append({"ok": False, "reason": "register spills", "mutations": [{"min_blocks": 8}]})

        sur = SweepSurrogate()
        stats = sur.fit(records, target_metric="decode_tok_s")
        self.assertTrue(sur.is_fitted)
        self.assertEqual(stats.n_samples, 28)
        self.assertGreater(stats.spearman_rho, 0.85)
        self.assertGreater(stats.pairwise_accuracy, 0.85)
        self.assertLess(stats.mae, 15.0)
        self.assertGreater(spearman_rank_corr([1, 2, 3, 4], [1, 2, 3, 4]), 0.99)
        self.assertEqual(pairwise_ranking_accuracy([1, 2, 3], [1, 2, 3]), 1.0)

        # Held-out optimum (mb=4, sk=2, pdl=True) must predict higher than poor (mb=1, sk=4, pdl=False).
        pred_opt, std_opt = sur.predict({"min_blocks": 4, "split_k": 2, "use_pdl": True})
        pred_bad, _ = sur.predict({"min_blocks": 1, "split_k": 4, "use_pdl": False})
        self.assertGreater(pred_opt, pred_bad + 40.0)

        # Far-out unseen point should have higher uncertainty than an observed training point.
        _, std_seen = sur.predict({"min_blocks": 4, "split_k": 1, "use_pdl": True})
        _, std_far = sur.predict({"min_blocks": 16, "split_k": 8, "use_pdl": True})
        self.assertGreater(std_far, std_seen)
        self.assertGreater(std_opt, 0.0)

        # UCB ranking over full 30-point space with top_k=6 & explore_frac=0.2 keeps top-1 optimum
        # and reserves exploration slot(s).
        all_cands = [
            {"min_blocks": mb, "split_k": sk, "use_pdl": pdl}
            for mb in (1, 2, 4, 6, 8)
            for sk in (1, 2, 4)
            for pdl in (False, True)
        ]
        all_cands.append({"min_blocks": 16, "split_k": 8, "use_pdl": True})  # high-uncertainty explore point
        ranked = sur.rank_candidates(all_cands, top_k=6, explore_frac=0.2)
        self.assertEqual(len(ranked), 6)
        # Top-3 must include the true held-out optimum (4, 2, True)
        top3_pts = [r.candidate for r in ranked[:3]]
        self.assertIn({"min_blocks": 4, "split_k": 2, "use_pdl": True}, top3_pts)
        self.assertTrue(any(r.is_exploration for r in ranked))

    def test_surrogate_jsonl_and_lam_sweep_warm_start_integration(self) -> None:
        from laminar_opt.lam_sweep import (
            LamMutation,
            build_arg_parser,
            rank_mutations_with_surrogate,
        )
        from laminar_opt.surrogate import SweepSurrogate

        # Verify CLI parser accepts --use-surrogate, --auto-schedule, --surrogate-log, --top-k
        ap = build_arg_parser()
        parsed = ap.parse_args(
            [
                "stdlib/tunable_demo.lam",
                "--kernel",
                "tunable_nvfp4_gemv_k2048",
                "--bundle-dir",
                "/tmp/b",
                "--model",
                "/models/m",
                "--use-surrogate",
                "--auto-schedule",
                "--surrogate-log",
                "/tmp/log.jsonl",
                "--top-k",
                "5",
                "--explore-frac",
                "0.25",
            ]
        )
        self.assertTrue(parsed.use_surrogate)
        self.assertTrue(parsed.warm_start_analytical)
        self.assertEqual(parsed.surrogate_log, "/tmp/log.jsonl")
        self.assertEqual(parsed.top_k, 5)
        self.assertAlmostEqual(parsed.explore_frac, 0.25)

        mutations = [
            LamMutation(target="tunable_nvfp4_gemv_k2048", min_blocks=mb, pdl_enabled=pdl, schedule_overrides={"split_k": str(sk)})
            for mb in (2, 4, 6)
            for sk in (1, 2)
            for pdl in (False, True)
        ]
        self.assertEqual(len(mutations), 12)

        fake_auto_sched = {
            "source": "stdlib/tunable_demo.lam",
            "target": {"id": "rtx5090", "sm_count": 170, "hbm_bw_gbs": 1697.5},
            "kernels": [
                {
                    "kernel_name": "tunable_nvfp4_gemv_k2048",
                    "entry_symbol": "tunable_nvfp4_gemv_k2048",
                    "candidates": [
                        {
                            "rank": 1,
                            "params": {"min_blocks": 4, "split_k": 2, "use_pdl": True},
                            "estimate": {"predicted_us": 4.2},
                        },
                        {
                            "rank": 2,
                            "params": {"min_blocks": 6, "split_k": 2, "use_pdl": True},
                            "estimate": {"predicted_us": 4.5},
                        },
                        {
                            "rank": 3,
                            "params": {"min_blocks": 2, "split_k": 1, "use_pdl": False},
                            "estimate": {"predicted_us": 8.9},
                        },
                    ],
                }
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "history.jsonl"
            hist = [
                {"ok": True, "mutations": [{"min_blocks": 2, "pdl_enabled": False, "schedule_overrides": {"split_k": "1"}}], "decode_tok_s": 310.0},
                {"ok": True, "mutations": [{"min_blocks": 4, "pdl_enabled": True, "schedule_overrides": {"split_k": "2"}}], "decode_tok_s": 355.0},
                {"ok": True, "mutations": [{"min_blocks": 6, "pdl_enabled": True, "schedule_overrides": {"split_k": "1"}}], "decode_tok_s": 342.0},
                {"ok": True, "mutations": [{"min_blocks": 2, "pdl_enabled": True, "schedule_overrides": {"split_k": "2"}}], "decode_tok_s": 335.0},
            ]
            log_path.write_text("\n".join(json.dumps(r) for r in hist) + "\n")

            # Test fit_jsonl directly
            sur = SweepSurrogate()
            fstats = sur.fit_jsonl(log_path)
            self.assertEqual(fstats.n_samples, 4)

            # Test combined surrogate + analytical warm-start pruning 12 -> 4 candidates (3x reduction)
            fake_proc = mock.Mock(stdout=json.dumps(fake_auto_sched), stderr="", returncode=0)
            with mock.patch("laminar_opt.lam_sweep.subprocess.run", return_value=fake_proc) as m_run:
                selected, ranked = rank_mutations_with_surrogate(
                    mutations,
                    surrogate_log=log_path,
                    warm_start_analytical=True,
                    lam_path="stdlib/tunable_demo.lam",
                    kernel="tunable_nvfp4_gemv_k2048",
                    target="rtx5090",
                    top_k=4,
                    explore_frac=0.25,
                    laminar_bin="/usr/bin/laminar",
                )
            m_run.assert_called_once()
            self.assertEqual(len(selected), 4)
            self.assertEqual(len(ranked), 4)
            # Both top analytical/surrogate winners (min_blocks=4 and 6, split_k=2, pdl=True) must be in top-2.
            top2_pairs = {(m.min_blocks, m.pdl_enabled, m.schedule_overrides.get("split_k")) for m in selected[:2]}
            self.assertIn((4, True, "2"), top2_pairs)
            self.assertIn((6, True, "2"), top2_pairs)
            # And the slow (min_blocks=2, split_k=1, pdl=False) candidate must be pruned out of top-2.
            self.assertNotIn((2, False, "1"), top2_pairs)

            # With analytical-only warm-start (no surrogate log), rank #1 follows `laminar auto-schedule` strictly.
            with mock.patch("laminar_opt.lam_sweep.subprocess.run", return_value=fake_proc):
                ws_only, _ = rank_mutations_with_surrogate(
                    mutations,
                    warm_start_analytical=True,
                    lam_path="stdlib/tunable_demo.lam",
                    kernel="tunable_nvfp4_gemv_k2048",
                    target="rtx5090",
                    top_k=3,
                    laminar_bin="/usr/bin/laminar",
                )
            self.assertEqual(len(ws_only), 3)
            self.assertEqual(ws_only[0].min_blocks, 4)
            self.assertIs(ws_only[0].pdl_enabled, True)
            self.assertEqual(ws_only[0].schedule_overrides.get("split_k"), "2")


class TestTuneGeneric(unittest.TestCase):
    def test_body_spec_parsing_and_metal_harness_generation(self) -> None:
        from laminar_opt.tune_generic import (
            apply_body_param_overrides,
            generate_metal_microbench_mm,
            parse_kernel_body_spec,
        )

        lam_src = Path("stdlib/qwen27b_generic.lam").read_text()
        spec = parse_kernel_body_spec(lam_src, "qwen27b_q4_g64_gemv_k5120")
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertEqual(spec.op_kind, "quant_gemv")
        self.assertEqual(spec.get_int("m", 0), 5120)
        self.assertEqual(spec.get_int("k", 0), 5120)
        self.assertEqual(spec.get_str("weight", ""), "int4_g64")

        mutated = apply_body_param_overrides(
            lam_src, "qwen27b_gated_gqa_decode_24q_4kv", {"split_kv": 16}
        )
        spec_gqa = parse_kernel_body_spec(mutated, "qwen27b_gated_gqa_decode_24q_4kv")
        assert spec_gqa is not None
        self.assertEqual(spec_gqa.get_int("split_kv", 0), 16)

        emitted_stub = {
            "entry_symbol": "qwen27b_q4_g64_gemv_k5120",
            "launch_grid": [320, 1, 1],
            "launch_block": [256, 1, 1],
            "source": "kernel void qwen27b_q4_g64_gemv_k5120() { float(residual[row]); }",
        }
        mm = generate_metal_microbench_mm(spec, emitted_stub, Path("/tmp/test.metal"))
        self.assertIsNotNone(mm)
        assert mm is not None
        self.assertIn("BENCH_JSON=", mm)
        self.assertIn("compile_msl", mm)

    def test_tune_generic_closed_loop_emits_manifest_and_filters_failures(self) -> None:
        from laminar_opt.cli import main as cli_main
        from laminar_opt.tune_generic import tune_generic_lam

        fake_reports = [
            {
                "kernel_name": "qwen27b_q4_g64_gemv_k5120",
                "entry_symbol": "qwen27b_q4_g64_gemv_k5120",
                "op_kind": "quant_gemv",
                "target_id": "metal-m5-max",
                "target_arch": "metal",
                "default_estimate": {"predicted_us": 42.0, "predicted_bw_gbs": 350.0},
                "candidates": [
                    {
                        "rank": 1,
                        "params": {"threads": 256, "rows_per_warp": 2},
                        "estimate": {"predicted_us": 33.0, "predicted_bw_gbs": 445.0},
                    },
                    {
                        "rank": 2,
                        "params": {"threads": 128, "rows_per_warp": 4},
                        "estimate": {"predicted_us": 38.0, "predicted_bw_gbs": 390.0},
                    },
                    {
                        "rank": 3,
                        "params": {"threads": 128, "rows_per_warp": 2},
                        "estimate": {"predicted_us": 40.0, "predicted_bw_gbs": 370.0},
                    },
                ],
            }
        ]

        def fake_emit(src: str, kname: str, params: dict, arch: str, **kwargs: object) -> dict:
            t = params.get("threads", 128)
            r = params.get("rows_per_warp", 2)
            return {
                "entry_symbol": kname,
                "file_ext": "metal",
                "dynamic_smem_bytes": 0,
                "launch_grid": [320, 1, 1],
                "launch_block": [t, 1, 1],
                "source": f"// threads={t} rpw={r}\nkernel void {kname}() {{}}\n",
            }

        def fake_metal_eval(body: object, emitted: dict, **kwargs: object) -> tuple[bool, str, dict]:
            if "threads=256" in emitted["source"]:
                return True, "", {"us": 31.2, "gb_s": 472.5, "pct_bw": 88.8, "max_err": 0.002, "parity_ok": True}
            if "rows_per_warp=4" in emitted["source"] or "rpw=4" in emitted["source"]:
                # Simulate parity failure that must be rejected!
                return True, "", {"us": 20.0, "gb_s": 700.0, "pct_bw": 131.0, "max_err": 1.25, "parity_ok": False}
            return True, "", {"us": 39.5, "gb_s": 373.0, "pct_bw": 70.1, "max_err": 0.002, "parity_ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            lam_copy = tmp_dir / "qwen27b.lam"
            lam_copy.write_text(Path("stdlib/qwen27b_generic.lam").read_text())
            out_dir = tmp_dir / "tuned_bundle"
            archive_path = tmp_dir / "tune.jsonl"

            with (
                mock.patch("laminar_opt.tune_generic.run_auto_schedule", return_value=fake_reports),
                mock.patch("laminar_opt.tune_generic.load_native_tune_space", side_effect=RuntimeError("mocked")),
                mock.patch("laminar_opt.tune_generic.emit_mutated_kernel", side_effect=fake_emit),
                mock.patch("laminar_opt.tune_generic._eval_metal_candidate", side_effect=fake_metal_eval),
            ):
                res = tune_generic_lam(
                    lam_copy,
                    target="metal-m5-max",
                    kernels=["qwen27b_q4_g64_gemv_k5120"],
                    budget=3,
                    batch_size=2,
                    out_dir=out_dir,
                    archive=archive_path,
                    apply_winners=True,
                )

            self.assertTrue(res["ok"])
            k0 = res["kernels"][0]
            self.assertEqual(k0["evaluated"], 3)
            self.assertEqual(k0["valid_count"], 2)  # parity failure rejected!
            self.assertEqual(k0["winner"]["params"]["threads"], 256)
            self.assertAlmostEqual(k0["winner"]["gb_s"], 472.5)
            self.assertTrue((out_dir / "manifest.json").is_file())
            self.assertTrue((out_dir / "metal-m5-max" / "qwen27b_q4_g64_gemv_k5120.metal").is_file())
            manifest = json.loads((out_dir / "manifest.json").read_text())
            self.assertEqual(manifest["schema_version"], 1)
            self.assertEqual(manifest["entries"][0]["block_threads"], 256)
            self.assertEqual(len(manifest["entries"][0]["sha256"]), 64)
            self.assertEqual(len(archive_path.read_text().splitlines()), 3)

            # Verify CLI dry-run path.
            out_manifest = tmp_dir / "dry_manifest.json"
            with (
                mock.patch("laminar_opt.tune_generic.run_auto_schedule", return_value=fake_reports),
                mock.patch("laminar_opt.tune_generic.load_native_tune_space", side_effect=RuntimeError("mocked")),
                mock.patch("laminar_opt.tune_generic.emit_mutated_kernel", side_effect=fake_emit),
            ):
                rc = cli_main([
                    "tune-generic",
                    str(lam_copy),
                    "--target", "metal-m5-max",
                    "--kernel", "qwen27b_q4_g64_gemv_k5120",
                    "--dry-run",
                    "--out-manifest", str(out_manifest),
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_manifest.is_file())

    def test_run_auto_schedule_unwraps_kernels_envelope(self) -> None:
        from laminar_opt.tune_generic import run_auto_schedule

        envelope = {
            "source": "stdlib/qwen27b_generic.lam",
            "target": "metal-m5-max",
            "kernels": [
                {"kernel_name": "qwen27b_q4_g64_gemv_k5120", "target_id": "metal-m5-max", "candidates": []},
                {"kernel_name": "qwen27b_nvfp4_swiglu_5120_17408", "target_id": "metal-m5-max", "candidates": []},
            ],
        }
        cp = mock.Mock(returncode=0, stdout=json.dumps(envelope), stderr="")
        with mock.patch("laminar_opt.tune_generic.subprocess.run", return_value=cp):
            reps = run_auto_schedule("stdlib/qwen27b_generic.lam", "metal-m5-max", laminar_bin="laminar")
        self.assertEqual([r["kernel_name"] for r in reps], [
            "qwen27b_q4_g64_gemv_k5120",
            "qwen27b_nvfp4_swiglu_5120_17408",
        ])


if __name__ == "__main__":
    unittest.main()
