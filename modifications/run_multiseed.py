from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modifications.stats_utils import read_jsonl, summarize


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Run multiple seeds and aggregate")
    p.add_argument("--cfg", required=True, type=str)
    p.add_argument("--data-root", required=True, type=str)
    p.add_argument("--variant", required=True, choices=["token_fusion", "late_fusion", "early_fusion", "image_only"])
    p.add_argument("--fusion-mode", default="concat", choices=["add", "concat"])
    p.add_argument("--early-fusion-channels", type=int, default=8)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--outdir", required=True, type=str)
    p.add_argument("--pretrain", type=str, default=None, help="Pretrained checkpoint path (maps to config.MODEL.PRETRAINED).")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--imbalance", choices=["none", "loss_weight"], default="none")
    p.add_argument("--meta-mask-prob", type=float, default=0.0)
    p.add_argument("--meta-mask-type", choices=["constant", "linear"], default="constant")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--save-preds", action="store_true")
    p.add_argument("--save-confusion", action="store_true")
    p.add_argument("--save-best", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--no-stream", action="store_true", help="Do not stream per-run output (only write summary).")
    p.add_argument("--opts", nargs="+", default=None, help="yacs overrides: KEY VALUE ...")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    out_root = Path(args.outdir) / args.variant
    out_root.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_root / "runs.jsonl"

    with open(jsonl_path, "w", encoding="utf-8") as out_f:
        for seed in args.seeds:
            cmd = [
                sys.executable,
                "-m",
                "modifications.train_eval",
                "--cfg",
                args.cfg,
                "--data-root",
                args.data_root,
                "--variant",
                args.variant,
                "--fusion-mode",
                args.fusion_mode,
                "--early-fusion-channels",
                str(args.early_fusion_channels),
                "--seed",
                str(seed),
                "--outdir",
                str(out_root),
                "--imbalance",
                args.imbalance,
                "--meta-mask-prob",
                str(args.meta_mask_prob),
                "--meta-mask-type",
                args.meta_mask_type,
            ]
            if args.pretrain is not None:
                cmd += ["--pretrain", args.pretrain]
            if args.eval_only:
                cmd.append("--eval-only")
            if args.save_preds:
                cmd.append("--save-preds")
            if args.save_confusion:
                cmd.append("--save-confusion")
            if args.save_best:
                cmd.append("--save-best")
            if args.no_pretrained:
                cmd.append("--no-pretrained")
            if args.epochs is not None:
                cmd += ["--epochs", str(args.epochs)]
            if args.batch_size is not None:
                cmd += ["--batch-size", str(args.batch_size)]
            if args.num_workers is not None:
                cmd += ["--num-workers", str(args.num_workers)]
            if args.opts:
                cmd += ["--opts", *args.opts]

            if args.no_stream:
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    raise RuntimeError(
                        "train_eval failed.\n"
                        f"cmd: {cmd}\n"
                        f"returncode: {proc.returncode}\n"
                        f"stdout:\n{proc.stdout}\n"
                        f"stderr:\n{proc.stderr}\n"
                    )
                combined = proc.stdout.splitlines()
            else:
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                combined = []
                assert p.stdout is not None
                for line in p.stdout:
                    print(line, end="")
                    combined.append(line.rstrip("\n"))
                rc = p.wait()
                if rc != 0:
                    raise RuntimeError("train_eval failed.\n" f"cmd: {cmd}\n" f"returncode: {rc}\n")

            # train_eval prints a single JSON line at the end
            last_json = None
            for line in combined[::-1]:
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    last_json = line
                    break
            if last_json is None:
                raise RuntimeError(f"Missing JSON payload in stdout for seed={seed}")
            out_f.write(last_json + "\n")

    rows = read_jsonl(jsonl_path)
    acc = summarize([r["metrics"]["val"]["acc"] for r in rows])
    print(f"Wrote {jsonl_path}")
    print(f"acc: mean={acc.mean:.4f} std={acc.std:.4f} (n={acc.n})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
