"""Native `.lam` multi-kernel autotuner for Laminar bundles.

Mutates kernel attributes (`#[occupancy(...)]`, `#[pdl(...)]`, and `schedule { ... }`
knobs) directly in `.lam` source files, compiles via `laminar build`, enforces the
4-gate hardware oracle (0-spill `nvcc`, `pdl_audit.py`, 100% bit-exact `generated_ids`
parity, and live `siphon bench` throughput), and records Pareto winners to JSONL.
"""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .oracle import parse_bench_output, parse_pdl_audit, parse_ptxas
from .probe import run_shell
from .surrogate import RankedCandidate, SweepSurrogate, load_sweep_jsonl

_RE_ENTRY = re.compile(r'#\[entry\("([^"]+)"\)\]')
_RE_KERNEL_DECL = re.compile(r"^\s*kernel\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_RE_OCCUPANCY = re.compile(r"^(\s*)#\[occupancy\((.*)\)\]\s*$")
_RE_PDL = re.compile(r"^(\s*)#\[pdl\((.*)\)\]\s*$")
_RE_GENERATED_IDS = re.compile(r"generated_ids=([0-9,]+)")


@dataclass(frozen=True)
class KernelBlockSpan:
    """Line-index span [attr_start, decl_line] of a kernel declaration in a `.lam` file."""

    kernel_name: str
    entry_symbol: str
    attr_start: int
    decl_line: int
    occ_line: int | None
    pdl_line: int | None


@dataclass
class LamMutation:
    """Attribute / schedule override applied to one kernel inside a `.lam` file."""

    target: str
    min_blocks: int | None = None
    max_regs: int | None = None
    clear_max_regs: bool = False
    pdl_enabled: bool | None = None
    pdl_wait_after_preload: bool | None = None
    pdl_trigger: str | None = None
    schedule_overrides: dict[str, str] = field(default_factory=dict)

    def label(self) -> str:
        parts: list[str] = [self.target]
        if self.min_blocks is not None:
            parts.append(f"mb={self.min_blocks}")
        if self.max_regs is not None:
            parts.append(f"mr={self.max_regs}")
        elif self.clear_max_regs:
            parts.append("mr=auto")
        if self.pdl_enabled is not None:
            parts.append(f"pdl={int(self.pdl_enabled)}")
        if self.pdl_wait_after_preload is not None:
            parts.append(f"wap={int(self.pdl_wait_after_preload)}")
        if self.pdl_trigger is not None:
            parts.append(f"trig={self.pdl_trigger}")
        for k, v in sorted(self.schedule_overrides.items()):
            parts.append(f"{k}={v}")
        return ":".join(parts)


@dataclass
class LamCandidateResult:
    label: str
    mutations: list[dict[str, Any]]
    ok: bool
    reason: str = ""
    regs: int | None = None
    spills_bytes: int = 0
    smem_bytes: int = 0
    pdl_ok: bool | None = None
    parity_ok: bool | None = None
    decode_tok_s: float | None = None
    delta_tok_s: float | None = None
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def index_lam_kernels(source: str) -> dict[str, KernelBlockSpan]:
    """Index every `kernel` block in a `.lam` source by both kernel name and `#[entry]` symbol."""
    lines = source.splitlines()
    spans: dict[str, KernelBlockSpan] = {}
    i = 0
    while i < len(lines):
        m = _RE_KERNEL_DECL.match(lines[i])
        if not m:
            i += 1
            continue
        kname = m.group(1)
        attr_start = i
        entry_sym = kname
        occ_line: int | None = None
        pdl_line: int | None = None
        j = i - 1
        while j >= 0:
            s = lines[j].strip()
            if s.startswith("#["):
                attr_start = j
                if em := _RE_ENTRY.search(s):
                    entry_sym = em.group(1)
                if _RE_OCCUPANCY.match(lines[j]):
                    occ_line = j
                if _RE_PDL.match(lines[j]):
                    pdl_line = j
                j -= 1
            elif s == "" or s.startswith("//"):
                j -= 1
            else:
                break
        span = KernelBlockSpan(
            kernel_name=kname,
            entry_symbol=entry_sym,
            attr_start=attr_start,
            decl_line=i,
            occ_line=occ_line,
            pdl_line=pdl_line,
        )
        spans[kname] = span
        spans[entry_sym] = span
        i += 1
    return spans


def _update_attr_kv(
    inner: str,
    updates: dict[str, str | None],
) -> str:
    """Update or insert `key = val` pairs inside an attribute argument list."""
    items: list[tuple[str, str]] = []
    # Split on top-level commas (respecting parentheses like early_stage(0)).
    depth = 0
    cur: list[str] = []
    raw_parts: list[str] = []
    for ch in inner:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            raw_parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        part = "".join(cur).strip()
        if part:
            raw_parts.append(part)

    seen: set[str] = set()
    for part in raw_parts:
        if "=" not in part:
            continue
        k, v = [p.strip() for p in part.split("=", 1)]
        seen.add(k)
        if k in updates:
            new_v = updates[k]
            if new_v is not None:
                items.append((k, new_v))
        else:
            items.append((k, v))

    for k, new_v in updates.items():
        if k not in seen and new_v is not None:
            items.append((k, new_v))

    return ", ".join(f"{k} = {v}" for k, v in items)


def apply_lam_mutations(source: str, mutations: list[LamMutation]) -> str:
    """Apply one or more `LamMutation` edits to a `.lam` source string."""
    lines = source.splitlines()
    for mut in mutations:
        spans = index_lam_kernels( "\n".join(lines) )
        if mut.target not in spans:
            raise KeyError(f"kernel {mut.target!r} not found in .lam source")
        span = spans[mut.target]

        # 1. Mutate #[occupancy(...)]
        if mut.min_blocks is not None or mut.max_regs is not None or mut.clear_max_regs:
            occ_updates: dict[str, str | None] = {}
            if mut.min_blocks is not None:
                occ_updates["min_blocks"] = str(mut.min_blocks)
            if mut.max_regs is not None:
                occ_updates["max_regs"] = str(mut.max_regs)
            elif mut.clear_max_regs:
                occ_updates["max_regs"] = None
            if span.occ_line is not None:
                m = _RE_OCCUPANCY.match(lines[span.occ_line])
                assert m is not None
                indent, inner = m.group(1), m.group(2)
                new_inner = _update_attr_kv(inner, occ_updates)
                lines[span.occ_line] = f"{indent}#[occupancy({new_inner})]"
            else:
                if "max_spills" not in occ_updates:
                    occ_updates["max_spills"] = "0"
                new_inner = _update_attr_kv("", occ_updates)
                lines.insert(span.decl_line, f"#[occupancy({new_inner})]")
                # Re-index after insertion
                spans = index_lam_kernels("\n".join(lines))
                span = spans[mut.target]

        # 2. Mutate #[pdl(...)]
        if (
            mut.pdl_enabled is not None
            or mut.pdl_wait_after_preload is not None
            or mut.pdl_trigger is not None
        ):
            pdl_updates: dict[str, str | None] = {}
            if mut.pdl_enabled is not None:
                pdl_updates["enabled"] = "true" if mut.pdl_enabled else "false"
            if mut.pdl_wait_after_preload is not None:
                pdl_updates["wait_after_preload"] = (
                    "true" if mut.pdl_wait_after_preload else "false"
                )
            if mut.pdl_trigger is not None:
                pdl_updates["trigger"] = mut.pdl_trigger
            if span.pdl_line is not None:
                m = _RE_PDL.match(lines[span.pdl_line])
                assert m is not None
                indent, inner = m.group(1), m.group(2)
                new_inner = _update_attr_kv(inner, pdl_updates)
                lines[span.pdl_line] = f"{indent}#[pdl({new_inner})]"
            else:
                new_inner = _update_attr_kv("", pdl_updates)
                lines.insert(span.decl_line, f"#[pdl({new_inner})]")
                spans = index_lam_kernels("\n".join(lines))
                span = spans[mut.target]

        # 3. Mutate schedule { ... } entries within this kernel (before intrinsic body)
        if mut.schedule_overrides:
            in_sched = False
            for idx in range(span.decl_line, len(lines)):
                stripped = lines[idx].strip()
                if stripped.startswith("schedule {"):
                    in_sched = True
                    continue
                if in_sched:
                    if stripped == "}":
                        break
                    for sk, sv in mut.schedule_overrides.items():
                        pat = re.compile(rf"^(\s*{re.escape(sk)}\s*:\s*)([^,]+)(,?\s*)$")
                        if sm := pat.match(lines[idx]):
                            lines[idx] = f"{sm.group(1)}{sv}{sm.group(3)}"
                elif idx > span.decl_line and _RE_KERNEL_DECL.match(lines[idx]):
                    break

    return "\n".join(lines) + ("\n" if source.endswith("\n") else "")


def extract_generated_ids(output: str) -> str | None:
    """Extract the `generated_ids=...` line from `siphon bench` stdout/stderr."""
    if m := _RE_GENERATED_IDS.search(output):
        return m.group(1)
    return None


@dataclass(frozen=True)
class NativeTuneSpace:
    """Native `.lam` `tune { ... }` search space loaded via `laminar inspect --tune-json`."""

    kernel_name: str
    entry_symbol: str
    target: str | None
    params: list[dict[str, Any]]
    constraints: list[str]
    cartesian_size: int
    valid_count: int
    truncated: bool
    valid_points: list[dict[str, Any]]

    def to_mutations(self, *, use_entry_symbol: bool = False) -> list[LamMutation]:
        """Convert every hardware-pruned legal tune point into a `LamMutation`."""
        target_name = self.entry_symbol if use_entry_symbol else self.kernel_name
        return [tune_point_to_mutation(target_name, pt) for pt in self.valid_points]


def tune_point_to_mutation(target_kernel: str, point: dict[str, Any]) -> LamMutation:
    """Map one native `tune { ... }` point dictionary onto a `LamMutation`."""
    min_blocks: int | None = None
    max_regs: int | None = None
    clear_max_regs = False
    pdl_enabled: bool | None = None
    pdl_wait_after_preload: bool | None = None
    pdl_trigger: str | None = None
    schedule_overrides: dict[str, str] = {}

    for key, val in point.items():
        if key == "min_blocks" and isinstance(val, int) and not isinstance(val, bool):
            min_blocks = val
        elif key == "max_regs":
            if val in (None, "none", 0):
                clear_max_regs = True
            elif isinstance(val, int) and not isinstance(val, bool):
                max_regs = val
        elif key in ("use_pdl", "pdl", "pdl_enabled") and isinstance(val, bool):
            pdl_enabled = val
        elif key in ("wait_after_preload", "pdl_wait_after_preload") and isinstance(val, bool):
            pdl_wait_after_preload = val
        elif key in ("pdl_trigger", "trigger") and isinstance(val, str):
            pdl_trigger = val
        else:
            if isinstance(val, bool):
                schedule_overrides[key] = "true" if val else "false"
            else:
                schedule_overrides[key] = str(val)

    return LamMutation(
        target=target_kernel,
        min_blocks=min_blocks,
        max_regs=max_regs,
        clear_max_regs=clear_max_regs,
        pdl_enabled=pdl_enabled,
        pdl_wait_after_preload=pdl_wait_after_preload,
        pdl_trigger=pdl_trigger,
        schedule_overrides=schedule_overrides,
    )


def _resolve_laminar_bin(laminar_bin: str | Path | None = None) -> str:
    """Locate the `laminar` CLI binary from explicit path, local Cargo target dirs, or PATH."""
    if laminar_bin is not None:
        return str(laminar_bin)
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        p
        for p in (
            repo_root / "target" / "release" / "laminar",
            repo_root / "target" / "debug" / "laminar",
        )
        if p.is_file()
    ]
    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return str(candidates[0])
    found = shutil.which("laminar")
    if found:
        return found
    return "laminar"


def load_native_tune_space(
    lam_path: Path | str,
    kernel: str | None = None,
    *,
    target: str | None = None,
    laminar_bin: str | Path | None = None,
    max_points: int = 4096,
) -> NativeTuneSpace:
    """Load a `.lam` kernel's native `tune { ... }` space via `laminar inspect --tune-json`.

    Prunes illegal schedules against `target` (e.g. `"rtx5090"`, `"rtx4090"`, `"metal-m5-max"`)
    using Laminar's authoritative Rust evaluator rather than regex parsing.
    """
    exe = _resolve_laminar_bin(laminar_bin)
    cmd = [
        exe,
        "inspect",
        str(lam_path),
        "--tune-json",
        "--max-points",
        str(max_points),
    ]
    if kernel is not None:
        cmd.extend(["--kernel", kernel])
    if target is not None:
        cmd.extend(["--target", target])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    payload = json.loads(proc.stdout)
    kernels = payload.get("kernels", [])
    if not kernels:
        raise ValueError(f"laminar inspect returned no kernels for {lam_path}")

    selected: dict[str, Any] | None = None
    if kernel is not None:
        for item in kernels:
            if item.get("kernel_name") == kernel or item.get("entry_symbol") == kernel:
                selected = item
                break
        if selected is None:
            raise KeyError(f"kernel {kernel!r} not found in {lam_path}")
    else:
        for item in kernels:
            if item.get("has_tune_space"):
                selected = item
                break
        if selected is None:
            selected = kernels[0]

    target_obj = payload.get("target")
    resolved_target = target_obj.get("id") if isinstance(target_obj, dict) else target
    return NativeTuneSpace(
        kernel_name=str(selected["kernel_name"]),
        entry_symbol=str(selected.get("entry_symbol", selected["kernel_name"])),
        target=resolved_target,
        params=list(selected.get("params", [])),
        constraints=list(selected.get("constraints", [])),
        cartesian_size=int(selected.get("cartesian_size", 0)),
        valid_count=int(selected.get("valid_count", 0)),
        truncated=bool(selected.get("truncated", False)),
        valid_points=list(selected.get("valid_points", [])),
    )


def _arch_to_target_preset(arch: str) -> str:
    a = arch.strip().lower()
    if "89" in a:
        return "rtx4090"
    if "metal" in a:
        return "metal-m5-max"
    if "vulkan" in a:
        return "vulkan-radv"
    if "avx512" in a:
        return "cpu-avx512"
    if "neon" in a:
        return "cpu-neon"
    return "rtx5090"


def load_analytical_schedule(
    lam_path: Path | str,
    kernel: str | None = None,
    *,
    target: str = "rtx5090",
    top_k: int = 32,
    laminar_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Invoke `laminar auto-schedule --json` to get analytically ranked schedules and physics estimates."""
    exe = _resolve_laminar_bin(laminar_bin)
    cmd = [
        exe,
        "auto-schedule",
        str(lam_path),
        "--target",
        target,
        "--top",
        str(max(1, top_k)),
        "--json",
    ]
    if kernel is not None:
        cmd.extend(["--kernel", kernel])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def _analytical_scores_for_mutations(
    mutations: list[LamMutation],
    auto_sched_payload: dict[str, Any],
) -> tuple[list[float] | None, dict[str, Any] | None]:
    """Map `laminar auto-schedule --json` candidate predictions onto a list of `LamMutation`s."""
    target_spec = auto_sched_payload.get("target") if isinstance(auto_sched_payload, dict) else None
    kernels = auto_sched_payload.get("kernels", []) if isinstance(auto_sched_payload, dict) else []
    if not kernels:
        return None, target_spec if isinstance(target_spec, dict) else None

    # Build lookup by canonicalized mutation label (using both kernel_name and entry_symbol).
    score_by_label: dict[str, float] = {}
    for krep in kernels:
        kname = str(krep.get("kernel_name", ""))
        entry = str(krep.get("entry_symbol", kname))
        for cand in krep.get("candidates", []):
            params = cand.get("params")
            est = cand.get("estimate")
            if not isinstance(params, dict) or not isinstance(est, dict):
                continue
            pred_us = est.get("predicted_us")
            if not isinstance(pred_us, (int, float)) or pred_us <= 0:
                continue
            # Higher analytical prior score = lower predicted latency (`-predicted_us`).
            score = -float(pred_us)
            for name in {kname, entry}:
                if name:
                    m = tune_point_to_mutation(name, params)
                    score_by_label[m.label()] = score

    if not score_by_label:
        return None, target_spec if isinstance(target_spec, dict) else None

    fallback = min(score_by_label.values()) - 1.0
    scores = [score_by_label.get(m.label(), fallback) for m in mutations]
    return scores, target_spec if isinstance(target_spec, dict) else None


def rank_mutations_with_surrogate(
    mutations: list[LamMutation],
    *,
    surrogate: SweepSurrogate | None = None,
    surrogate_log: Path | str | None = None,
    warm_start_analytical: bool = False,
    lam_path: Path | str | None = None,
    kernel: str | None = None,
    target: str = "rtx5090",
    top_k: int | None = None,
    explore_frac: float = 0.2,
    ucb_beta: float = 1.5,
    laminar_bin: str | Path | None = None,
) -> tuple[list[LamMutation], list[RankedCandidate]]:
    """Pre-rank candidate `LamMutation`s using a learned `SweepSurrogate` and/or `laminar auto-schedule`."""
    if not mutations:
        return [], []

    analytical_scores: list[float] | None = None
    target_spec: dict[str, Any] | None = None
    if warm_start_analytical and lam_path is not None:
        payload = load_analytical_schedule(
            lam_path,
            kernel=kernel,
            target=target,
            top_k=max(len(mutations), 64),
            laminar_bin=laminar_bin,
        )
        analytical_scores, target_spec = _analytical_scores_for_mutations(mutations, payload)

    model = surrogate if surrogate is not None else SweepSurrogate()
    if not model.is_fitted and surrogate_log is not None:
        records = load_sweep_jsonl(surrogate_log)
        if records:
            model.fit(records, target_spec=target_spec)

    if not model.is_fitted and analytical_scores is None:
        limit = len(mutations) if top_k is None else max(1, min(top_k, len(mutations)))
        chosen = mutations[:limit]
        ranked = [
            RankedCandidate(
                index=i,
                candidate=m,
                predicted_score=0.0,
                uncertainty=1.0,
                ucb_score=0.0,
            )
            for i, m in enumerate(chosen)
        ]
        return chosen, ranked

    ranked = model.rank_candidates(
        mutations,
        top_k=top_k,
        explore_frac=explore_frac,
        ucb_beta=ucb_beta,
        target_spec=target_spec,
        analytical_scores=analytical_scores,
    )
    return [r.candidate for r in ranked], ranked


def eval_lam_candidate_remote(
    *,
    lam_path: Path,
    mutations: list[LamMutation],
    bundle_dir: str,
    model_path: str,
    arch: str = "cuda-sm120a",
    ssh: str | None = None,
    laminar_dir: str = "~/dev/laminar",
    siphon_dir: str = "~/dev/siphon-mirrors/dsl-dropin",
    siphon_bin: str = "./target/release/siphon",
    steps: int = 100,
    extra_args: list[str] | None = None,
    expected_ids: str | None = None,
    baseline_tok_s: float | None = None,
    lock: str | None = "/tmp/gpu.lock",
    allow_spills: bool = False,
) -> tuple[LamCandidateResult, str | None]:
    """Patch one `.lam` file, rebuild affected kernel(s) into `bundle_dir`, run 4 gates, return result + generated_ids."""
    t0 = time.monotonic()
    label = "+".join(m.label() for m in mutations) or "baseline"
    orig_src = lam_path.read_text()
    mutated_src = apply_lam_mutations(orig_src, mutations) if mutations else orig_src

    spans = index_lam_kernels(mutated_src)
    target_entries: list[str] = []
    for m in mutations:
        if m.target in spans:
            entry = spans[m.target].entry_symbol
            if entry not in target_entries:
                target_entries.append(entry)
    if not target_entries:
        target_entries = sorted({s.entry_symbol for s in spans.values()})

    nvcc_arch = "sm_89" if "89" in arch else "sm_120a"
    is_sm89 = nvcc_arch == "sm_89"
    bench_extra = " ".join(shlex.quote(a) for a in (extra_args or ["--no-mtp"]))
    lock_prefix = f"flock {shlex.quote(lock)} " if lock else ""

    # Stage mutated .lam on target host via base64 to avoid escaping issues.
    import base64

    b64 = base64.b64encode(mutated_src.encode("utf-8")).decode("ascii")
    tmp_lam = "/tmp/laminar_sweep_cand.lam"
    tmp_emit = "/tmp/laminar_sweep_emit"
    targets_csv = ",".join(target_entries)

    only_flags = " ".join(f"--only {shlex.quote(e)}" for e in target_entries)
    if mutations:
        script = f"""set -euo pipefail
export PATH="$HOME/.pixi/bin:$HOME/.cargo/bin:$PATH"
base64 -d > {tmp_lam} <<'B64_EOF'
{b64}
B64_EOF
rm -rf {tmp_emit}
cd {laminar_dir}
./target/release/laminar build {tmp_lam} --arch {shlex.quote(arch)} {only_flags} --out-dir {tmp_emit} >/dev/null

# Copy only the mutated kernel .cu file(s) into bundle_dir
cd {siphon_dir}
for fn in { " ".join(shlex.quote(e) for e in target_entries) }; do
  if [ ! -f "{tmp_emit}/${{fn}}.cu" ]; then
    echo "LAM_SWEEP_ERR=missing_emitted_${{fn}}"
    exit 1
  fi
  echo "=== NVCC_BEGIN:${{fn}} ==="
  pixi run nvcc -cubin -arch={nvcc_arch} --std=c++20 -I crates/siphon-cuda/src/ops/include -DSIPHON_SM89={1 if is_sm89 else 0} -Xptxas=-v "{tmp_emit}/${{fn}}.cu" -o "/tmp/laminar_sweep_${{fn}}.cubin" 2>&1
  echo "=== NVCC_END:${{fn}} ==="
  cp "{tmp_emit}/${{fn}}.cu" "{bundle_dir}/${{fn}}.cu"
done

if [ "{0 if is_sm89 else 1}" = "1" ]; then
  echo "=== PDL_BEGIN ==="
  pixi run python3 scripts/pdl_audit.py --kernels "{tmp_emit}" 2>&1
  echo "=== PDL_END ==="
fi

echo "=== BENCH_BEGIN ==="
{lock_prefix}env SIPHON_JIT_DIR="{bundle_dir}" pixi run {shlex.quote(siphon_bin)} bench \\
  {shlex.quote(model_path)} --weights nvfp4 --lm-head nvfp4 --kv fp8 --gdn-state fp8 \\
  {bench_extra} --steps {steps} 2>&1
echo "=== BENCH_END ==="
"""
    else:
        script = f"""set -euo pipefail
export PATH="$HOME/.pixi/bin:$HOME/.cargo/bin:$PATH"
cd {siphon_dir}
echo "=== BENCH_BEGIN ==="
{lock_prefix}env SIPHON_JIT_DIR="{bundle_dir}" pixi run {shlex.quote(siphon_bin)} bench \\
  {shlex.quote(model_path)} --weights nvfp4 --lm-head nvfp4 --kv fp8 --gdn-state fp8 \\
  {bench_extra} --steps {steps} 2>&1
echo "=== BENCH_END ==="
"""
    proc = run_shell(script, ssh=ssh, timeout=180)
    rc = proc.returncode
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    elapsed = round(time.monotonic() - t0, 2)

    if rc != 0:
        return (
            LamCandidateResult(
                label=label,
                mutations=[asdict(m) for m in mutations],
                ok=False,
                reason=f"command failed (rc={rc}): {out[-300:].strip()}",
                elapsed_s=elapsed,
            ),
            None,
        )

    # Parse nvcc ptxas info across mutated kernels
    max_regs = 0
    total_spills = 0
    max_smem = 0
    for fn in target_entries:
        m_nv = re.search(
            rf"=== NVCC_BEGIN:{re.escape(fn)} ===\n(.*?)=== NVCC_END:{re.escape(fn)} ===",
            out,
            re.S,
        )
        if m_nv:
            for kr in parse_ptxas(m_nv.group(1), default_arch=nvcc_arch):
                max_regs = max(max_regs, kr.registers)
                total_spills += kr.spill_stores + kr.spill_loads
                max_smem = max(max_smem, kr.smem_bytes)

    if total_spills > 0 and not allow_spills:
        return (
            LamCandidateResult(
                label=label,
                mutations=[asdict(m) for m in mutations],
                ok=False,
                reason=f"register spills detected ({total_spills} bytes)",
                regs=max_regs or None,
                spills_bytes=total_spills,
                smem_bytes=max_smem,
                elapsed_s=elapsed,
            ),
            None,
        )

    pdl_ok: bool | None = None
    if not is_sm89:
        m_pdl = re.search(r"=== PDL_BEGIN ===\n(.*?)=== PDL_END ===", out, re.S)
        if m_pdl:
            pdl = parse_pdl_audit(m_pdl.group(1), returncode=0)
            pdl_ok = pdl.ok
            if not pdl_ok:
                return (
                    LamCandidateResult(
                        label=label,
                        mutations=[asdict(m) for m in mutations],
                        ok=False,
                        reason=f"pdl_audit failed: {m_pdl.group(1).strip()[-200:]}",
                        regs=max_regs or None,
                        spills_bytes=total_spills,
                        smem_bytes=max_smem,
                        pdl_ok=False,
                        elapsed_s=elapsed,
                    ),
                    None,
                )

    m_bench = re.search(r"=== BENCH_BEGIN ===\n(.*?)=== BENCH_END ===", out, re.S)
    bench_out = m_bench.group(1) if m_bench else out
    gen_ids = extract_generated_ids(bench_out)
    parsed = parse_bench_output(bench_out)
    tok_s = parsed.tok_s if parsed.ok and parsed.tok_s > 0 else None

    parity_ok: bool | None = None
    if expected_ids is not None:
        parity_ok = gen_ids == expected_ids
        if not parity_ok:
            return (
                LamCandidateResult(
                    label=label,
                    mutations=[asdict(m) for m in mutations],
                    ok=False,
                    reason="bit-exact generated_ids mismatch",
                    regs=max_regs or None,
                    spills_bytes=total_spills,
                    smem_bytes=max_smem,
                    pdl_ok=pdl_ok,
                    parity_ok=False,
                    decode_tok_s=tok_s,
                    elapsed_s=elapsed,
                ),
                gen_ids,
            )

    delta = (tok_s - baseline_tok_s) if (tok_s is not None and baseline_tok_s is not None) else None
    return (
        LamCandidateResult(
            label=label,
            mutations=[asdict(m) for m in mutations],
            ok=tok_s is not None,
            reason="" if tok_s is not None else "could not parse decode tok/s",
            regs=max_regs or None,
            spills_bytes=total_spills,
            smem_bytes=max_smem,
            pdl_ok=pdl_ok,
            parity_ok=parity_ok,
            decode_tok_s=tok_s,
            delta_tok_s=round(delta, 2) if delta is not None else None,
            elapsed_s=elapsed,
        ),
        gen_ids,
    )


def coordinate_sweep_lam(
    *,
    lam_path: Path,
    search_space: list[tuple[str, list[LamMutation]]],
    bundle_dir: str,
    model_path: str,
    arch: str = "cuda-sm120a",
    ssh: str | None = None,
    laminar_dir: str = "~/dev/laminar",
    siphon_dir: str = "~/dev/siphon-mirrors/dsl-dropin",
    siphon_bin: str = "./target/release/siphon",
    steps: int = 120,
    extra_args: list[str] | None = None,
    min_gain_tok_s: float = 0.8,
    lock: str | None = "/tmp/gpu.lock",
    archive: Path | None = None,
    apply_winners: bool = False,
    use_surrogate: bool = False,
    surrogate_log: Path | None = None,
    warm_start_analytical: bool = False,
    surrogate_top_k: int | None = None,
    explore_frac: float = 0.2,
    target_preset: str | None = None,
    laminar_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Run greedy coordinate ascent over `.lam` kernel occupancy/schedule mutations.

    When `use_surrogate=True` and/or `warm_start_analytical=True`, each coordinate group's
    candidates are pre-ranked by `SweepSurrogate` (trained on `surrogate_log` + online
    trials) and/or `laminar auto-schedule --json` before live GPU evaluation.
    """
    working_src = lam_path.read_text()
    resolved_target = target_preset or _arch_to_target_preset(arch)
    surrogate_model: SweepSurrogate | None = None
    surrogate_records: list[dict[str, Any]] = []
    if use_surrogate:
        surrogate_model = SweepSurrogate()
        if surrogate_log is not None:
            surrogate_records = load_sweep_jsonl(surrogate_log)
            if surrogate_records:
                try:
                    stats = surrogate_model.fit(surrogate_records)
                    print(
                        f"[lam-sweep] surrogate trained on {stats.n_samples} records "
                        f"(LOO spearman={stats.spearman_rho:.3f}, mae={stats.mae:.2f})",
                        file=sys.stderr,
                        flush=True,
                    )
                except ValueError:
                    pass

    baseline_res, expected_ids = eval_lam_candidate_remote(
        lam_path=lam_path,
        mutations=[],
        bundle_dir=bundle_dir,
        model_path=model_path,
        arch=arch,
        ssh=ssh,
        laminar_dir=laminar_dir,
        siphon_dir=siphon_dir,
        siphon_bin=siphon_bin,
        steps=steps,
        extra_args=extra_args,
        lock=lock,
    )
    if not baseline_res.ok or baseline_res.decode_tok_s is None:
        return {"ok": False, "baseline": baseline_res.to_dict(), "trials": []}

    best_tok_s = baseline_res.decode_tok_s
    print(
        f"[lam-sweep] baseline: {best_tok_s:.2f} tok/s (regs={baseline_res.regs}, spills={baseline_res.spills_bytes})",
        file=sys.stderr,
        flush=True,
    )
    accepted: list[LamMutation] = []
    trials: list[dict[str, Any]] = [baseline_res.to_dict()]
    if archive:
        archive.parent.mkdir(parents=True, exist_ok=True)
        with archive.open("a") as fh:
            fh.write(json.dumps({"stage": "baseline", **baseline_res.to_dict()}) + "\n")

    for group_name, raw_candidates in search_space:
        candidates = list(raw_candidates)
        if use_surrogate or warm_start_analytical:
            kernel_hint = candidates[0].target if candidates else None
            candidates, ranked_meta = rank_mutations_with_surrogate(
                candidates,
                surrogate=surrogate_model if use_surrogate else None,
                warm_start_analytical=warm_start_analytical,
                lam_path=lam_path,
                kernel=kernel_hint,
                target=resolved_target,
                top_k=surrogate_top_k,
                explore_frac=explore_frac,
                laminar_bin=laminar_bin,
            )
            if len(candidates) < len(raw_candidates):
                print(
                    f"[lam-sweep] {group_name}: surrogate/analytical pruned {len(raw_candidates)} -> {len(candidates)} candidates "
                    f"(explore={sum(1 for r in ranked_meta if r.is_exploration)})",
                    file=sys.stderr,
                    flush=True,
                )

        group_best_mut: LamMutation | None = None
        group_best_tok = best_tok_s
        for cand in candidates:
            trial_muts = [*accepted, cand]
            res, _ = eval_lam_candidate_remote(
                lam_path=lam_path,
                mutations=trial_muts,
                bundle_dir=bundle_dir,
                model_path=model_path,
                arch=arch,
                ssh=ssh,
                laminar_dir=laminar_dir,
                siphon_dir=siphon_dir,
                siphon_bin=siphon_bin,
                steps=steps,
                extra_args=extra_args,
                expected_ids=expected_ids,
                baseline_tok_s=best_tok_s,
                lock=lock,
            )
            status = (
                f"{res.decode_tok_s:.2f} tok/s ({res.delta_tok_s:+.2f})"
                if res.ok and res.decode_tok_s is not None and res.delta_tok_s is not None
                else f"REJECT ({res.reason})"
            )
            print(
                f"[lam-sweep] {group_name} | {cand.label()} -> {status} [regs={res.regs}, spills={res.spills_bytes}, {res.elapsed_s}s]",
                file=sys.stderr,
                flush=True,
            )
            rec = {"stage": group_name, **res.to_dict()}
            trials.append(rec)
            if use_surrogate and surrogate_model is not None and res.ok and res.decode_tok_s is not None:
                surrogate_records.append(rec)
                if len(surrogate_records) >= 3:
                    try:
                        surrogate_model.fit(surrogate_records)
                    except ValueError:
                        pass
            if archive:
                with archive.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            if res.ok and res.decode_tok_s is not None and res.decode_tok_s > group_best_tok + min_gain_tok_s:
                group_best_tok = res.decode_tok_s
                group_best_mut = cand
        if group_best_mut is not None:
            accepted.append(group_best_mut)
            best_tok_s = group_best_tok
            print(
                f"[lam-sweep] ACCEPT {group_best_mut.label()} -> new best {best_tok_s:.2f} tok/s",
                file=sys.stderr,
                flush=True,
            )
        # Re-emit accepted state (or original baseline) into bundle_dir so the next group starts clean.
        restore_src = apply_lam_mutations(working_src, accepted) if accepted else working_src
        restore_spans = index_lam_kernels(restore_src)
        restore_entries = sorted({restore_spans[c.target].entry_symbol for c in candidates if c.target in restore_spans})
        if restore_entries:
            import base64

            b64 = base64.b64encode(restore_src.encode("utf-8")).decode("ascii")
            restore_only = " ".join(f"--only {shlex.quote(e)}" for e in restore_entries)
            restore_script = f"""set -euo pipefail
export PATH="$HOME/.pixi/bin:$HOME/.cargo/bin:$PATH"
base64 -d > /tmp/laminar_sweep_restore.lam <<'B64_EOF'
{b64}
B64_EOF
rm -rf /tmp/laminar_sweep_restore_emit
cd {laminar_dir}
./target/release/laminar build /tmp/laminar_sweep_restore.lam --arch {shlex.quote(arch)} {restore_only} --out-dir /tmp/laminar_sweep_restore_emit >/dev/null
for fn in {" ".join(shlex.quote(e) for e in restore_entries)}; do
  cp "/tmp/laminar_sweep_restore_emit/${{fn}}.cu" "{bundle_dir}/${{fn}}.cu"
done
"""
            run_shell(restore_script, ssh=ssh, timeout=60)

    if apply_winners and accepted:
        lam_path.write_text(apply_lam_mutations(working_src, accepted))

    return {
        "ok": True,
        "baseline_tok_s": baseline_res.decode_tok_s,
        "best_tok_s": best_tok_s,
        "gain_tok_s": round(best_tok_s - baseline_res.decode_tok_s, 2),
        "accepted": [asdict(m) for m in accepted],
        "trials": trials,
    }


def build_arg_parser() -> "Any":
    """Build CLI argument parser for standalone `python3 -m laminar_opt.lam_sweep` execution."""
    import argparse

    ap = argparse.ArgumentParser(
        prog="lam_sweep",
        description="Coordinate-ascent & surrogate-guided autotuner for Laminar `.lam` kernels",
    )
    ap.add_argument("lam_file", help="Path to local `.lam` file")
    ap.add_argument("--kernel", action="append", required=True, help="Target kernel or #[entry] name")
    ap.add_argument("--bundle-dir", required=True, help="Target JIT bundle directory on target host")
    ap.add_argument("--model", required=True, help="Model checkpoint path on target host")
    ap.add_argument("--arch", default="cuda-sm120a")
    ap.add_argument("--target", help="TargetSpec preset (defaults from --arch, e.g. rtx5090, rtx4090, metal-m5-max)")
    ap.add_argument("--ssh", help="Optional remote SSH host")
    ap.add_argument("--laminar-dir", default="~/dev/laminar")
    ap.add_argument("--siphon-dir", default="~/dev/siphon-mirrors/dsl-dropin")
    ap.add_argument("--siphon-bin", default="./target/release/siphon")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--min-gain", type=float, default=0.8)
    ap.add_argument("--archive", help="Append-only JSONL archive path")
    ap.add_argument("--apply", action="store_true", help="Write winning mutations back to lam_file")
    ap.add_argument(
        "--use-surrogate",
        action="store_true",
        help="Pre-rank candidate schedules with the learned Ridge+RBF UCB surrogate",
    )
    ap.add_argument(
        "--surrogate-log",
        help="Historical JSONL sweep telemetry log used to train the surrogate before live runs",
    )
    ap.add_argument(
        "--warm-start-analytical",
        "--auto-schedule",
        dest="warm_start_analytical",
        action="store_true",
        help="Warm-start candidate ranking via `laminar auto-schedule --json`",
    )
    ap.add_argument("--top-k", type=int, help="Keep only top-K surrogate/analytical candidates per group")
    ap.add_argument("--explore-frac", type=float, default=0.2, help="UCB exploration fraction (default: 0.2)")
    ap.add_argument("--laminar-bin", help="Explicit path to `laminar` CLI binary")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    lam_path = Path(args.lam_file)
    target = args.target or _arch_to_target_preset(args.arch)
    search_space: list[tuple[str, list[LamMutation]]] = []
    for kname in args.kernel:
        space = load_native_tune_space(
            lam_path,
            kernel=kname,
            target=target,
            laminar_bin=args.laminar_bin,
        )
        search_space.append((kname, space.to_mutations()))
    res = coordinate_sweep_lam(
        lam_path=lam_path,
        search_space=search_space,
        bundle_dir=args.bundle_dir,
        model_path=args.model,
        arch=args.arch,
        ssh=args.ssh,
        laminar_dir=args.laminar_dir,
        siphon_dir=args.siphon_dir,
        siphon_bin=args.siphon_bin,
        steps=args.steps,
        min_gain_tok_s=args.min_gain,
        archive=Path(args.archive) if args.archive else None,
        apply_winners=args.apply,
        use_surrogate=args.use_surrogate,
        surrogate_log=Path(args.surrogate_log) if args.surrogate_log else None,
        warm_start_analytical=args.warm_start_analytical,
        surrogate_top_k=args.top_k,
        explore_frac=args.explore_frac,
        target_preset=target,
        laminar_bin=args.laminar_bin,
    )
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
