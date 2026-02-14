from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modifications.stats_utils import extract_metric, paired_bootstrap_mean_diff, read_jsonl, summarize


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Compare two multi-seed run sets")
    p.add_argument("--a", required=True, help="runs.jsonl for condition A")
    p.add_argument("--b", required=True, help="runs.jsonl for condition B")
    p.add_argument("--metric", default="val.acc", help="Metric key inside the run payload, e.g. 'val.acc' or 'test.acc'")
    p.add_argument("--iters", type=int, default=50_000)
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    a_rows = read_jsonl(args.a)
    b_rows = read_jsonl(args.b)
    a = extract_metric(a_rows, args.metric)
    b = extract_metric(b_rows, args.metric)

    sa = summarize(a)
    sb = summarize(b)
    print(f"A: mean={sa.mean:.4f} std={sa.std:.4f} (n={sa.n})")
    print(f"B: mean={sb.mean:.4f} std={sb.std:.4f} (n={sb.n})")
    stats = paired_bootstrap_mean_diff(a, b, iters=args.iters)
    print(f"mean(A-B)={stats['mean_diff']:.4f} 95%CI=({stats['ci95_lo']:.4f},{stats['ci95_hi']:.4f}) p={stats['p_bootstrap_two_sided']:.4g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
