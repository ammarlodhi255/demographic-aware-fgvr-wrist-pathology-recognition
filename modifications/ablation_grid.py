from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modifications.stats_utils import read_jsonl, summarize


@dataclass(frozen=True)
class Condition:
    name: str
    variant: str
    imbalance: str = "none"
    meta_mask_prob: float = 0.0
    meta_mask_type: str = "constant"
    fusion_mode: str = "concat"
    early_fusion_channels: int = 8


DEFAULT_GRID: list[Condition] = [
    Condition(name="token_fusion", variant="token_fusion"),
    Condition(name="image_only", variant="image_only"),
    Condition(name="late_fusion_concat", variant="late_fusion", fusion_mode="concat"),
    Condition(name="early_fusion_ch8", variant="early_fusion", early_fusion_channels=8),
    Condition(name="token_fusion_mask0.2", variant="token_fusion", meta_mask_prob=0.2),
    Condition(name="token_fusion_loss_weight", variant="token_fusion", imbalance="loss_weight"),
]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Run a small ablation grid (multi-seed per condition)")
    p.add_argument("--cfg", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--opts", nargs="+", default=None, help="yacs overrides: KEY VALUE ...")
    return p.parse_args()


def _run_condition(args: argparse.Namespace, cond: Condition) -> Path:
    out_root = Path(args.outdir) / "grid" / cond.name
    out_root.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "modifications.run_multiseed",
        "--cfg",
        args.cfg,
        "--data-root",
        args.data_root,
        "--variant",
        cond.variant,
        "--fusion-mode",
        cond.fusion_mode,
        "--early-fusion-channels",
        str(cond.early_fusion_channels),
        "--seeds",
        *[str(s) for s in args.seeds],
        "--outdir",
        str(out_root),
        "--imbalance",
        cond.imbalance,
        "--meta-mask-prob",
        str(cond.meta_mask_prob),
        "--meta-mask-type",
        cond.meta_mask_type,
    ]
    if args.eval_only:
        cmd.append("--eval-only")
    if args.epochs is not None:
        cmd += ["--epochs", str(args.epochs)]
    if args.batch_size is not None:
        cmd += ["--batch-size", str(args.batch_size)]
    if args.num_workers is not None:
        cmd += ["--num-workers", str(args.num_workers)]
    if args.opts:
        cmd += ["--opts", *args.opts]
    subprocess.run(cmd, check=True)
    return out_root / cond.variant / "runs.jsonl"


def main() -> int:
    args = _parse_args()
    results = []
    for cond in DEFAULT_GRID:
        runs_jsonl = _run_condition(args, cond)
        rows = read_jsonl(runs_jsonl)
        acc = summarize([r["metrics"]["acc"] for r in rows])
        macro_recall = summarize([r["metrics"]["macro_recall"] for r in rows])
        results.append(
            {
                "condition": cond.name,
                "variant": cond.variant,
                "imbalance": cond.imbalance,
                "meta_mask_prob": cond.meta_mask_prob,
                "fusion_mode": cond.fusion_mode,
                "acc_mean": acc.mean,
                "acc_std": acc.std,
                "macro_recall_mean": macro_recall.mean,
                "macro_recall_std": macro_recall.std,
                "n": acc.n,
                "runs_jsonl": str(runs_jsonl),
            }
        )

    out_path = Path(args.outdir) / "grid" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {out_path}")
    for r in results:
        print(f"{r['condition']}: acc={r['acc_mean']:.4f}±{r['acc_std']:.4f} macro_recall={r['macro_recall_mean']:.4f}±{r['macro_recall_std']:.4f} (n={r['n']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
