from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


@dataclass(frozen=True)
class Summary:
    n: int
    mean: float
    std: float
    values: np.ndarray


def summarize(values: Iterable[float]) -> Summary:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        raise ValueError("No values to summarize.")
    return Summary(n=int(arr.size), mean=float(arr.mean()), std=float(arr.std(ddof=1) if arr.size > 1 else 0.0), values=arr)


def paired_bootstrap_mean_diff(
    a: np.ndarray,
    b: np.ndarray,
    *,
    iters: int = 50_000,
    seed: int = 0,
) -> dict[str, float]:
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: a={a.shape}, b={b.shape}")
    if a.ndim != 1:
        raise ValueError("Expected 1D arrays.")
    n = a.size
    if n < 2:
        raise ValueError("Need at least 2 paired samples for bootstrap.")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iters, n))
    diffs = (a[idx] - b[idx]).mean(axis=1)
    diff_mean = float((a - b).mean())
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    p_two_sided = float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {
        "n": float(n),
        "mean_diff": diff_mean,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_bootstrap_two_sided": p_two_sided,
    }


def extract_metric(rows: list[dict[str, Any]], metric: str) -> np.ndarray:
    def get_metric_value(row: dict[str, Any]) -> float:
        if "metrics" not in row:
            raise KeyError("Missing 'metrics' in row.")
        metrics = row["metrics"]

        # Back-compat: older payloads stored flat metrics dict at row["metrics"][metric].
        if "." not in metric:
            if isinstance(metrics, dict) and metric in metrics:
                return float(metrics[metric])
            # Newer payloads store metrics under metrics["val"][metric]
            if isinstance(metrics, dict) and "val" in metrics and isinstance(metrics["val"], dict) and metric in metrics["val"]:
                return float(metrics["val"][metric])
            raise KeyError(f"Missing metric '{metric}'.")

        # Nested key: e.g., "val.acc" or "test.macro_recall"
        cur: Any = metrics
        for part in metric.split("."):
            if not isinstance(cur, dict) or part not in cur:
                raise KeyError(f"Missing metric '{metric}'.")
            cur = cur[part]
        return float(cur)

    out = [get_metric_value(r) for r in rows]
    return np.asarray(out, dtype=np.float64)
