from __future__ import annotations

'''
python -m modifications.compute_mean_std --root "output/ablation/token_fusion/age_only/MetaFG_meta_2" --split test
'''

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Compute mean±std over seed metrics.json files")
    p.add_argument(
        "--root",
        required=True,
        help="Folder containing seed subfolders, each with metrics.json (e.g., .../early_fusion/MetaFG_meta_0).",
    )
    p.add_argument("--split", default="test", choices=["test", "val"], help="Which split metrics to aggregate.")
    p.add_argument(
        "--recursive",
        action="store_true",
        help="Also search recursively for metrics.json under --root (useful if seed dirs are nested).",
    )
    p.add_argument("--strict", action="store_true", help="Fail if any seed is missing the requested split.")
    return p.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_split_metrics(payload: dict[str, Any], split: str) -> dict[str, float] | None:
    # Expected (new): payload["metrics"][split] is a dict[str, float]
    metrics = payload.get("metrics")
    if isinstance(metrics, dict) and split in metrics and isinstance(metrics[split], dict):
        out: dict[str, float] = {}
        for k, v in metrics[split].items():
            try:
                out[str(k)] = float(v)
            except (TypeError, ValueError):
                continue
        return out or None
    return None


def _find_metrics_files(root: Path, recursive: bool) -> list[Path]:
    root = root.resolve()
    candidates: list[Path] = []
    # Common case: root/<seed_dir>/metrics.json
    for child in sorted(root.iterdir(), key=lambda p: p.name):
        if child.is_dir():
            p = child / "metrics.json"
            if p.exists():
                candidates.append(p)
    if candidates or not recursive:
        return candidates
    return sorted(root.rglob("metrics.json"), key=lambda p: p.as_posix())


def main() -> int:
    args = _parse_args()
    root = Path(args.root)
    files = _find_metrics_files(root, args.recursive)
    if not files:
        raise SystemExit(f"No metrics.json files found under: {root}")

    per_seed: list[tuple[str, dict[str, float]]] = []
    missing: list[str] = []
    for f in files:
        payload = _load_json(f)
        split_metrics = _extract_split_metrics(payload, args.split)
        if split_metrics is None:
            missing.append(str(f))
            continue
        seed_name = f.parent.name
        per_seed.append((seed_name, split_metrics))

    if missing and args.strict:
        raise SystemExit(f"Missing '{args.split}' metrics in:\n" + "\n".join(missing))

    if not per_seed:
        raise SystemExit(f"Found metrics.json files, but none contained '{args.split}' metrics.")

    # Union of metric keys across seeds; compute mean/std for keys present in all seeds.
    keys = sorted(set().union(*(m.keys() for _, m in per_seed)))
    values_by_key: dict[str, list[float]] = {k: [] for k in keys}
    for _seed, m in per_seed:
        for k in keys:
            if k in m:
                values_by_key[k].append(float(m[k]))

    summary: dict[str, Any] = {"root": str(root), "split": args.split, "n": len(per_seed), "metrics": {}}
    print(f"Found {len(per_seed)} runs with '{args.split}' metrics under: {root}")
    for k in keys:
        arr = np.asarray(values_by_key[k], dtype=np.float64)
        if arr.size != len(per_seed):
            # Skip partially missing keys (keeps output clean for inconsistent payloads).
            continue
        mean = float(arr.mean())
        std = float(arr.std(ddof=1) if arr.size > 1 else 0.0)
        summary["metrics"][k] = {"mean": mean, "std": std}
        print(f"{k}: {mean:.6f} ± {std:.6f}")

    out_path = root / f"mean_std_{args.split}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

