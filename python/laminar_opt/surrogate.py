"""Zero-dependency learned surrogate cost model for Laminar kernel autotuning.

Combines:
1. Standardized numeric feature extraction from `(mutation_params, kernel_meta, target_spec)`
   and historical JSONL sweep telemetry records.
2. Linear Ridge trend + RBF-kernel Ridge residual regression (pure Python stdlib `math`,
   zero external ML dependencies required).
3. Kernel-distance / GP-style predictive uncertainty (`sigma(x)`) for Upper Confidence Bound
   (`UCB = pred + beta * sigma`) candidate ranking with an explicit exploration budget.
4. Leave-One-Out Cross-Validation (LOOCV) diagnostics (`spearman_rho`, `mae`, `rmse`,
   `pairwise_accuracy`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

_LOAD_POLICY_MAP: dict[str, float] = {
    "cached_ca": 0.0,
    "streaming_cs": 1.0,
    "streaming_l2": 1.0,
    "evict_first_l2": 2.0,
    "cp_async": 3.0,
    "tma_bulk": 4.0,
}

_PDL_TRIGGER_MAP: dict[str, float] = {
    "none": 0.0,
    "after_store": 1.0,
    "before_epilogue": 2.0,
    "early_stage(0)": 3.0,
    "early_stage(1)": 3.5,
    "early_stage(2)": 4.0,
}

_CANONICAL_NUMERIC_KEYS: tuple[str, ...] = (
    "min_blocks",
    "max_regs",
    "threads",
    "rows_per_warp",
    "rows_per_tg",
    "split_k",
    "split_kv",
    "tile_m",
    "tile_n",
    "tile_k",
    "vec_bytes",
    "unroll",
    "stages",
    "preload",
    "use_pdl",
    "wait_after_preload",
    "load_code",
    "pdl_trigger_code",
    "smem_kib",
    "waves_est",
    "target_sm_count",
    "target_bw_gbs",
)


@dataclass(frozen=True)
class SurrogateFitStats:
    """Leave-one-out cross-validation and model metadata returned by `SweepSurrogate.fit`."""

    n_samples: int
    n_features: int
    target_metric: str
    maximize: bool
    mae: float
    rmse: float
    spearman_rho: float
    pairwise_accuracy: float
    length_scale: float
    ridge_alpha: float


@dataclass(frozen=True)
class RankedCandidate:
    """One candidate schedule ranked by `SweepSurrogate.rank_candidates`."""

    index: int
    candidate: Any
    predicted_score: float
    uncertainty: float
    ucb_score: float
    is_exploration: bool = False
    analytical_prior: float | None = None


def _to_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(float(val)) else default
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "yes", "on"):
            return 1.0
        if s in ("false", "no", "off", "none", "auto", ""):
            return 0.0
        if s in _LOAD_POLICY_MAP:
            return _LOAD_POLICY_MAP[s]
        if s in _PDL_TRIGGER_MAP:
            return _PDL_TRIGGER_MAP[s]
        if s.startswith("early_stage(") and s.endswith(")"):
            inner = s[len("early_stage(") : -1].strip()
            try:
                return 3.0 + 0.5 * float(inner)
            except ValueError:
                return 3.0
        try:
            f = float(s)
            return f if math.isfinite(f) else default
        except ValueError:
            return default
    return default


def _candidate_to_param_dict(cand: Any) -> dict[str, Any]:
    """Normalize a tune point dict, `LamMutation`, or JSONL sweep record into a flat param dict."""
    if isinstance(cand, dict):
        # JSONL sweep record emitted by `lam_sweep.py`: {"mutations": [{...}], "regs": ..., "smem_bytes": ...}
        if "mutations" in cand and isinstance(cand["mutations"], list):
            merged: dict[str, Any] = {}
            for mut in cand["mutations"]:
                if isinstance(mut, dict):
                    merged.update(_flatten_mutation_dict(mut))
            if cand.get("smem_bytes") is not None:
                merged.setdefault("smem_bytes", cand["smem_bytes"])
            if cand.get("regs") is not None:
                merged.setdefault("observed_regs", cand["regs"])
            return merged
        # Ranked schedule from `laminar auto-schedule --json`
        if "params" in cand and isinstance(cand["params"], dict):
            merged = dict(cand["params"])
            est = cand.get("estimate")
            if isinstance(est, dict):
                if "smem_bytes" in est:
                    merged.setdefault("smem_bytes", est["smem_bytes"])
                if "wave_efficiency" in est:
                    merged.setdefault("wave_efficiency", est["wave_efficiency"])
            return merged
        return _flatten_mutation_dict(cand)

    # Dataclass / LamMutation-like object
    if hasattr(cand, "schedule_overrides") or hasattr(cand, "min_blocks"):
        raw = {
            "min_blocks": getattr(cand, "min_blocks", None),
            "max_regs": getattr(cand, "max_regs", None),
            "pdl_enabled": getattr(cand, "pdl_enabled", None),
            "pdl_wait_after_preload": getattr(cand, "pdl_wait_after_preload", None),
            "pdl_trigger": getattr(cand, "pdl_trigger", None),
            "schedule_overrides": getattr(cand, "schedule_overrides", None) or {},
        }
        return _flatten_mutation_dict(raw)

    raise TypeError(f"unsupported candidate type for surrogate feature extraction: {type(cand)!r}")


def _flatten_mutation_dict(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if k in ("target", "label", "reason", "stage", "ok", "pdl_ok", "parity_ok", "clear_max_regs"):
            continue
        if k == "schedule_overrides" and isinstance(v, dict):
            for sk, sv in v.items():
                out[sk] = sv
        elif v is not None:
            out[k] = v
    return out


def extract_feature_map(
    candidate: Any,
    *,
    kernel_meta: dict[str, Any] | None = None,
    target_spec: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Extract a rich dictionary of numeric features for a schedule candidate."""
    params = _candidate_to_param_dict(candidate)
    meta = kernel_meta or {}
    t_spec = target_spec or {}

    min_blocks = _to_float(params.get("min_blocks", meta.get("min_blocks", 2.0)), 2.0)
    max_regs = _to_float(params.get("max_regs", meta.get("max_regs", 0.0)), 0.0)
    threads = _to_float(
        params.get("threads", params.get("block_threads", meta.get("threads", 128.0))),
        128.0,
    )
    rows_per_warp = _to_float(
        params.get("rows_per_warp", meta.get("rows_per_warp", 1.0)),
        1.0,
    )
    rows_per_tg = _to_float(params.get("rows_per_tg", rows_per_warp * max(1.0, threads / 32.0)), 4.0)
    split_k = _to_float(params.get("split_k", meta.get("split_k", 1.0)), 1.0)
    split_kv = _to_float(params.get("split_kv", meta.get("split_kv", 1.0)), 1.0)
    tile_m = _to_float(params.get("tile_m", meta.get("tile_m", 16.0)), 16.0)
    tile_n = _to_float(params.get("tile_n", meta.get("tile_n", 64.0)), 64.0)
    tile_k = _to_float(params.get("tile_k", meta.get("tile_k", 64.0)), 64.0)
    vec_bytes = _to_float(params.get("vec_bytes", meta.get("vec_bytes", 16.0)), 16.0)
    unroll = _to_float(params.get("unroll", meta.get("unroll", 2.0)), 2.0)
    stages = _to_float(params.get("stages", meta.get("stages", 1.0)), 1.0)
    preload = _to_float(params.get("preload", params.get("preload_stages", meta.get("preload", 0.0))), 0.0)

    pdl_raw = params.get(
        "use_pdl",
        params.get("pdl_enabled", params.get("pdl", meta.get("use_pdl", False))),
    )
    use_pdl = _to_float(pdl_raw, 0.0)
    wap_raw = params.get(
        "wait_after_preload",
        params.get("pdl_wait_after_preload", meta.get("wait_after_preload", False)),
    )
    wait_after_preload = _to_float(wap_raw, 0.0)

    load_raw = params.get("load", params.get("load_policy", meta.get("load", "cached_ca")))
    load_code = _to_float(load_raw, 0.0)
    trig_raw = params.get("pdl_trigger", params.get("trigger", meta.get("pdl_trigger", "none")))
    pdl_trigger_code = _to_float(trig_raw, 0.0)

    smem_bytes = _to_float(params.get("smem_bytes", params.get("smem", meta.get("smem_bytes", 0.0))), 0.0)
    if smem_bytes <= 0.0:
        smem_bytes = max(split_k, stages) * 16384.0
    smem_kib = smem_bytes / 1024.0

    sm_count = max(1.0, _to_float(t_spec.get("sm_count", meta.get("sm_count", 170.0)), 170.0))
    bw_gbs = max(1.0, _to_float(t_spec.get("hbm_bw_gbs", meta.get("hbm_bw_gbs", 1697.5)), 1697.5))
    grid_ctas = _to_float(
        params.get("grid_ctas", meta.get("grid_ctas", max(1.0, split_k * split_kv * 64.0))),
        64.0,
    )
    capacity = sm_count * max(1.0, min_blocks if min_blocks > 0 else 2.0)
    waves_est = grid_ctas / max(1.0, capacity)

    feats: dict[str, float] = {
        "min_blocks": min_blocks,
        "max_regs": max_regs,
        "threads": threads,
        "rows_per_warp": rows_per_warp,
        "rows_per_tg": rows_per_tg,
        "split_k": split_k,
        "split_kv": split_kv,
        "tile_m": tile_m,
        "tile_n": tile_n,
        "tile_k": tile_k,
        "vec_bytes": vec_bytes,
        "unroll": unroll,
        "stages": stages,
        "preload": preload,
        "use_pdl": use_pdl,
        "wait_after_preload": wait_after_preload,
        "load_code": load_code,
        "pdl_trigger_code": pdl_trigger_code,
        "smem_kib": smem_kib,
        "waves_est": waves_est,
        "target_sm_count": sm_count,
        "target_bw_gbs": bw_gbs,
        "log2_split_k": math.log2(max(1.0, split_k)),
        "log2_threads": math.log2(max(1.0, threads)),
        "occ_threads": threads * max(1.0, min_blocks if min_blocks > 0 else 2.0),
    }

    # Include any extra custom numeric tune parameters present in `params`.
    skip = {
        "decode_tok_s",
        "delta_tok_s",
        "tok_s",
        "gb_s",
        "us",
        "predicted_us",
        "elapsed_s",
        "regs",
        "spills_bytes",
        "smem_bytes",
        "observed_regs",
    }
    for k, v in params.items():
        if k not in feats and k not in skip:
            feats[f"extra:{k}"] = _to_float(v, 0.0)

    return feats


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Solve `A x = b` via Gaussian elimination with partial pivoting (pure Python)."""
    n = len(b)
    if n == 0:
        return []
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]

    for col in range(n):
        pivot_row = col
        pivot_val = abs(aug[col][col])
        for r in range(col + 1, n):
            cand = abs(aug[r][col])
            if cand > pivot_val:
                pivot_val = cand
                pivot_row = r
        if pivot_val < 1e-12:
            return None
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        piv = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= piv
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if abs(factor) < 1e-15:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


def _ranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Spearman rank correlation coefficient in `[-1.0, 1.0]`."""
    n = len(xs)
    if n < 2 or len(ys) != n:
        return 0.0
    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx < 1e-12 or dy < 1e-12:
        return 0.0
    return max(-1.0, min(1.0, num / (dx * dy)))


def pairwise_ranking_accuracy(truth: Sequence[float], pred: Sequence[float]) -> float:
    """Fraction of comparable pairs `(i, j)` ranked in the correct relative order."""
    n = len(truth)
    if n < 2 or len(pred) != n:
        return 1.0
    concordant = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            dt = truth[i] - truth[j]
            if abs(dt) < 1e-9:
                continue
            total += 1
            dp = pred[i] - pred[j]
            if (dt > 0 and dp > 0) or (dt < 0 and dp < 0):
                concordant += 1
            elif abs(dp) < 1e-9:
                concordant += 0.5  # type: ignore[assignment]
    return float(concordant) / float(total) if total > 0 else 1.0


def _sq_dist(u: Sequence[float], v: Sequence[float]) -> float:
    return sum((a - b) ** 2 for a, b in zip(u, v))


class SweepSurrogate:
    """Lightweight Ridge + RBF-kernel surrogate cost model with GP-style UCB ranking.

    Trains on Laminar JSONL sweep telemetry (`decode_tok_s`, `gb_s`, or `-us`) and
    pre-ranks `TuneSpace` points so live GPU sweeps evaluate only the most promising
    + highest-uncertainty candidates.
    """

    def __init__(
        self,
        *,
        ridge_alpha: float = 0.25,
        rbf_lambda: float = 0.08,
        length_scale: float | None = None,
        maximize: bool = True,
    ) -> None:
        self.ridge_alpha = max(1e-6, ridge_alpha)
        self.rbf_lambda = max(1e-6, rbf_lambda)
        self.configured_length_scale = length_scale
        self.maximize = maximize

        self._fitted = False
        self._target_metric = "decode_tok_s"
        self._feature_names: list[str] = []
        self._means: list[float] = []
        self._stds: list[float] = []
        self._y_mean: float = 0.0
        self._y_std: float = 1.0
        self._linear_weights: list[float] = []
        self._linear_bias: float = 0.0
        self._train_x: list[list[float]] = []
        self._train_y: list[float] = []
        self._rbf_alpha: list[float] = []
        self._k_inv: list[list[float]] = []
        self._length_scale: float = 1.5
        self._residual_var: float = 1.0
        self.fit_stats: SurrogateFitStats | None = None

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def _extract_target_value(
        self,
        record: dict[str, Any],
        target_metric: str | None,
    ) -> tuple[float | None, str]:
        if record.get("ok") is False:
            return None, target_metric or "decode_tok_s"
        if target_metric is not None:
            val = record.get(target_metric)
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                return float(val), target_metric
            return None, target_metric

        for key in ("decode_tok_s", "tok_s", "gb_s", "achieved_bw_gbs", "score", "us", "predicted_us"):
            val = record.get(key)
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                return float(val), key
        return None, "decode_tok_s"

    def _vectorize_raw(
        self,
        fmap: dict[str, float],
        feature_names: Sequence[str],
    ) -> list[float]:
        return [fmap.get(k, 0.0) for k in feature_names]

    def _standardize(self, raw_vec: Sequence[float]) -> list[float]:
        return [(v - m) / s for v, m, s in zip(raw_vec, self._means, self._stds)]

    def fit_jsonl(
        self,
        paths: Path | str | Sequence[Path | str],
        *,
        target_metric: str | None = None,
        kernel_meta: dict[str, Any] | None = None,
        target_spec: dict[str, Any] | None = None,
    ) -> SurrogateFitStats:
        """Load one or more JSONL sweep logs and fit the surrogate."""
        path_list = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
        records: list[dict[str, Any]] = []
        for path in path_list:
            if not path.is_file():
                continue
            for line in path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    records.append(obj)
        return self.fit(
            records,
            target_metric=target_metric,
            kernel_meta=kernel_meta,
            target_spec=target_spec,
        )

    def fit(
        self,
        records: Sequence[dict[str, Any]],
        *,
        target_metric: str | None = None,
        kernel_meta: dict[str, Any] | None = None,
        target_spec: dict[str, Any] | None = None,
    ) -> SurrogateFitStats:
        """Train linear Ridge + RBF-kernel Ridge surrogate on sweep records and compute LOOCV stats."""
        parsed: list[tuple[dict[str, float], float]] = []
        detected_metric = target_metric
        for rec in records:
            val, metric_name = self._extract_target_value(rec, detected_metric)
            if val is None:
                continue
            detected_metric = metric_name
            fmap = extract_feature_map(rec, kernel_meta=kernel_meta, target_spec=target_spec)
            parsed.append((fmap, val))

        if not parsed:
            raise ValueError("SweepSurrogate.fit requires at least 1 valid record with a numeric metric")

        metric_used = detected_metric or "decode_tok_s"
        self._target_metric = metric_used
        # If metric is latency (`us` / `predicted_us`) and caller didn't override, lower is better.
        eff_maximize = self.maximize
        if metric_used in ("us", "predicted_us", "ms_per_tok") and self.maximize:
            eff_maximize = False

        # Select non-constant features across training set (preserving canonical order).
        all_keys: list[str] = list(_CANONICAL_NUMERIC_KEYS)
        for fmap, _ in parsed:
            for k in sorted(fmap):
                if k not in all_keys:
                    all_keys.append(k)

        active_keys: list[str] = []
        means: list[float] = []
        stds: list[float] = []
        n = len(parsed)
        for k in all_keys:
            vals = [fmap.get(k, 0.0) for fmap, _ in parsed]
            mean = sum(vals) / n
            var = sum((v - mean) ** 2 for v in vals) / max(1, n)
            std = math.sqrt(var)
            if std > 1e-9:
                active_keys.append(k)
                means.append(mean)
                stds.append(std)
        if not active_keys:
            # All records have identical features -> keep a single dummy feature cleanly.
            active_keys = ["min_blocks"]
            means = [parsed[0][0].get("min_blocks", 0.0)]
            stds = [1.0]

        self._feature_names = active_keys
        self._means = means
        self._stds = stds

        xs = [self._standardize(self._vectorize_raw(fmap, active_keys)) for fmap, _ in parsed]
        raw_ys = [y if eff_maximize else -y for _, y in parsed]
        y_mean = sum(raw_ys) / n
        y_var = sum((y - y_mean) ** 2 for y in raw_ys) / max(1, n)
        y_std = math.sqrt(y_var) if y_var > 1e-12 else 1.0
        ys = [(y - y_mean) / y_std for y in raw_ys]

        self._y_mean = y_mean
        self._y_std = y_std
        self._train_x = xs
        self._train_y = ys

        # Choose RBF length scale from median pairwise Euclidean distance in standardized space.
        if self.configured_length_scale is not None:
            ell = max(0.1, self.configured_length_scale)
        else:
            dists: list[float] = []
            for i in range(n):
                for j in range(i + 1, n):
                    d = math.sqrt(_sq_dist(xs[i], xs[j]))
                    if d > 1e-9:
                        dists.append(d)
            if dists:
                dists.sort()
                ell = max(0.35, dists[len(dists) // 2])
            else:
                ell = max(1.0, math.sqrt(len(active_keys)))
        self._length_scale = ell

        # Fit model on full data
        w, b, alpha, k_inv, res_var = self._fit_arrays(xs, ys, ell)
        self._linear_weights = w
        self._linear_bias = b
        self._rbf_alpha = alpha
        self._k_inv = k_inv
        self._residual_var = res_var
        self._fitted = True

        # Leave-one-out cross-validation for honest ranking & error diagnostics.
        loo_preds: list[float] = []
        if n >= 3:
            for i in range(n):
                sub_x = xs[:i] + xs[i + 1 :]
                sub_y = ys[:i] + ys[i + 1 :]
                wi, bi, ai, _, _ = self._fit_arrays(sub_x, sub_y, ell)
                pred_norm = self._predict_norm_with_params(xs[i], sub_x, wi, bi, ai, ell)
                loo_preds.append(pred_norm * y_std + y_mean)
        else:
            for x in xs:
                pred_norm = self._predict_norm_with_params(x, xs, w, b, alpha, ell)
                loo_preds.append(pred_norm * y_std + y_mean)

        abs_errs = [abs(p - t) for p, t in zip(loo_preds, raw_ys)]
        mae = sum(abs_errs) / n
        rmse = math.sqrt(sum((p - t) ** 2 for p, t in zip(loo_preds, raw_ys)) / n)
        rho = spearman_rank_corr(raw_ys, loo_preds)
        pw_acc = pairwise_ranking_accuracy(raw_ys, loo_preds)

        stats = SurrogateFitStats(
            n_samples=n,
            n_features=len(active_keys),
            target_metric=metric_used,
            maximize=eff_maximize,
            mae=round(mae, 4),
            rmse=round(rmse, 4),
            spearman_rho=round(rho, 4),
            pairwise_accuracy=round(pw_acc, 4),
            length_scale=round(ell, 4),
            ridge_alpha=self.ridge_alpha,
        )
        self.fit_stats = stats
        return stats

    def _fit_arrays(
        self,
        xs: list[list[float]],
        ys: list[float],
        ell: float,
    ) -> tuple[list[float], float, list[float], list[list[float]], float]:
        n = len(xs)
        d = len(xs[0])

        # Stage 1: Linear Ridge (X^T X + lambda I) w = X^T y (with unpenalized intercept).
        xtx = [[0.0] * (d + 1) for _ in range(d + 1)]
        xty = [0.0] * (d + 1)
        for x, y in zip(xs, ys):
            row = [*x, 1.0]
            for i in range(d + 1):
                xty[i] += row[i] * y
                ri = row[i]
                for j in range(d + 1):
                    xtx[i][j] += ri * row[j]
        for i in range(d):
            xtx[i][i] += self.ridge_alpha
        xtx[d][d] += 1e-6

        sol = _solve_linear_system(xtx, xty)
        if sol is None:
            weights = [0.0] * d
            bias = sum(ys) / max(1, n)
        else:
            weights = sol[:d]
            bias = sol[d]

        residuals = [
            y - (sum(wi * xi for wi, xi in zip(weights, x)) + bias)
            for x, y in zip(xs, ys)
        ]

        # Stage 2: RBF-kernel Ridge on residuals: (K + rbf_lambda I) alpha = residuals.
        inv_2l2 = 1.0 / (2.0 * ell * ell)
        kmat = [[0.0] * n for _ in range(n)]
        for i in range(n):
            kmat[i][i] = 1.0 + self.rbf_lambda
            for j in range(i + 1, n):
                kij = math.exp(-_sq_dist(xs[i], xs[j]) * inv_2l2)
                kmat[i][j] = kij
                kmat[j][i] = kij

        alpha = _solve_linear_system(kmat, residuals)
        if alpha is None:
            # Nadaraya-Watson fallback if kernel matrix is numerically ill-conditioned.
            alpha = [r / (1.0 + self.rbf_lambda) for r in residuals]

        # Compute (K + lambda I)^{-1} for GP-style predictive uncertainty.
        k_inv = [[0.0] * n for _ in range(n)]
        for col in range(n):
            e = [1.0 if r == col else 0.0 for r in range(n)]
            inv_col = _solve_linear_system(kmat, e)
            if inv_col is not None:
                for r in range(n):
                    k_inv[r][col] = inv_col[r]
            else:
                k_inv[col][col] = 1.0 / (1.0 + self.rbf_lambda)

        res_var = sum(r * r for r in residuals) / max(1, n)
        res_var = max(res_var, 0.05)
        return weights, bias, alpha, k_inv, res_var

    def _predict_norm_with_params(
        self,
        x: Sequence[float],
        train_x: Sequence[Sequence[float]],
        weights: Sequence[float],
        bias: float,
        alpha: Sequence[float],
        ell: float,
    ) -> float:
        lin = sum(w * xi for w, xi in zip(weights, x)) + bias
        inv_2l2 = 1.0 / (2.0 * ell * ell)
        rbf = sum(
            a * math.exp(-_sq_dist(x, tx) * inv_2l2)
            for a, tx in zip(alpha, train_x)
        )
        return lin + rbf

    def predict(
        self,
        candidate: Any,
        *,
        kernel_meta: dict[str, Any] | None = None,
        target_spec: dict[str, Any] | None = None,
    ) -> tuple[float, float]:
        """Predict `(mean_score, std_uncertainty)` in the original metric scale (higher = better when maximizing)."""
        if not self._fitted:
            raise RuntimeError("SweepSurrogate.predict called before fit()")
        fmap = extract_feature_map(candidate, kernel_meta=kernel_meta, target_spec=target_spec)
        x = self._standardize(self._vectorize_raw(fmap, self._feature_names))
        pred_norm = self._predict_norm_with_params(
            x,
            self._train_x,
            self._linear_weights,
            self._linear_bias,
            self._rbf_alpha,
            self._length_scale,
        )

        # GP kernel predictive variance: 1 - k*^T (K + lambda I)^{-1} k*
        inv_2l2 = 1.0 / (2.0 * self._length_scale * self._length_scale)
        k_star = [math.exp(-_sq_dist(x, tx) * inv_2l2) for tx in self._train_x]
        quad = 0.0
        n = len(k_star)
        for i in range(n):
            ki = k_star[i]
            row = self._k_inv[i]
            quad += ki * sum(row[j] * k_star[j] for j in range(n))
        norm_var = max(1e-4, 1.0 - quad) * self._residual_var
        std = math.sqrt(norm_var) * self._y_std
        mean = pred_norm * self._y_std + self._y_mean
        return mean, std

    def rank_candidates(
        self,
        candidates: Sequence[Any],
        top_k: int | None = None,
        *,
        explore_frac: float = 0.2,
        ucb_beta: float = 1.5,
        kernel_meta: dict[str, Any] | None = None,
        target_spec: dict[str, Any] | None = None,
        analytical_scores: Sequence[float] | None = None,
    ) -> list[RankedCandidate]:
        """Rank candidates via UCB (`pred + ucb_beta * std`) with an explicit exploration reserve.

        If `analytical_scores` is provided (higher = better, e.g. `-predicted_us` or `predicted_bw_gbs`),
        it is standardized and blended as a warm-start prior (or used directly when unfitted).
        """
        n_cands = len(candidates)
        if n_cands == 0:
            return []
        limit = n_cands if top_k is None else max(1, min(top_k, n_cands))
        explore_frac = max(0.0, min(0.8, explore_frac))

        # Standardize optional analytical prior scores so they blend cleanly with surrogate predictions.
        prior_norm: list[float] | None = None
        if analytical_scores is not None and len(analytical_scores) == n_cands:
            p_mean = sum(analytical_scores) / n_cands
            p_std = math.sqrt(sum((s - p_mean) ** 2 for s in analytical_scores) / max(1, n_cands))
            p_std = p_std if p_std > 1e-9 else 1.0
            prior_norm = [(s - p_mean) / p_std for s in analytical_scores]

        scored: list[RankedCandidate] = []
        for idx, cand in enumerate(candidates):
            prior_val = analytical_scores[idx] if (analytical_scores is not None and len(analytical_scores) == n_cands) else None
            if self._fitted:
                mean, std = self.predict(cand, kernel_meta=kernel_meta, target_spec=target_spec)
                ucb = mean + ucb_beta * std
                if prior_norm is not None:
                    # Gently blend analytical physics prior (weight decays as training data grows).
                    prior_weight = 0.35 / math.sqrt(max(1.0, len(self._train_x) / 4.0))
                    ucb += prior_weight * prior_norm[idx] * self._y_std
            else:
                mean = prior_val if prior_val is not None else 0.0
                std = 1.0
                ucb = mean
            scored.append(
                RankedCandidate(
                    index=idx,
                    candidate=cand,
                    predicted_score=round(mean, 4),
                    uncertainty=round(std, 4),
                    ucb_score=round(ucb, 4),
                    is_exploration=False,
                    analytical_prior=prior_val,
                )
            )

        n_explore = int(math.ceil(limit * explore_frac)) if (self._fitted and limit >= 3 and explore_frac > 0.0) else 0
        n_exploit = max(1, limit - n_explore)

        by_ucb = sorted(scored, key=lambda r: (-r.ucb_score, -r.predicted_score, r.index))
        selected: list[RankedCandidate] = list(by_ucb[:n_exploit])
        chosen_indices = {r.index for r in selected}

        if len(selected) < limit:
            remaining = [r for r in scored if r.index not in chosen_indices]
            remaining.sort(key=lambda r: (-r.uncertainty, -r.ucb_score, r.index))
            for r in remaining[: limit - len(selected)]:
                selected.append(
                    RankedCandidate(
                        index=r.index,
                        candidate=r.candidate,
                        predicted_score=r.predicted_score,
                        uncertainty=r.uncertainty,
                        ucb_score=r.ucb_score,
                        is_exploration=True,
                        analytical_prior=r.analytical_prior,
                    )
                )

        return selected


def load_sweep_jsonl(paths: Path | str | Iterable[Path | str]) -> list[dict[str, Any]]:
    """Read valid JSON object lines from one or more Laminar sweep JSONL files."""
    if isinstance(paths, (str, Path)):
        path_list = [Path(paths)]
    else:
        path_list = [Path(p) for p in paths]
    out: list[dict[str, Any]] = []
    for p in path_list:
        if not p.is_file():
            continue
        for line in p.read_text().splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
    return out
