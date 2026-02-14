from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _slug(s: str) -> str:
    s = s.strip()
    s = re.sub(r"[^\w.\-]+", "_", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_") or "exp"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Run multiple variants and configs (sequential)")
    p.add_argument("--data-root", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument(
        "--variants",
        nargs="+",
        required=True,
        choices=["token_fusion", "late_fusion", "early_fusion", "image_only"],
    )
    p.add_argument(
        "--exp",
        nargs=2,
        action="append",
        required=True,
        metavar=("CFG", "PRETRAIN"),
        help="Repeatable: --exp <cfg.yaml> <pretrain.pth|none>",
    )

    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--imbalance", choices=["none", "loss_weight"], default="none")
    p.add_argument("--meta-mask-prob", type=float, default=0.0)
    p.add_argument("--meta-mask-type", choices=["constant", "linear"], default="constant")
    p.add_argument("--early-fusion-channels", type=int, default=8)
    p.add_argument("--save-best", action="store_true")
    p.add_argument("--save-preds", action="store_true")
    p.add_argument("--save-confusion", action="store_true")
    p.add_argument("--no-stream", action="store_true")
    p.add_argument("--opts", nargs="+", default=None, help="Extra yacs overrides: KEY VALUE ...")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for cfg_path, pretrain in args.exp:
        cfg_path = str(Path(cfg_path))
        pretrain_arg = None if pretrain.lower() == "none" else str(Path(pretrain).resolve())
        exp_name = _slug(f"{Path(cfg_path).stem}__{Path(pretrain_arg).stem if pretrain_arg else 'no_pretrain'}")
        exp_out = outdir / exp_name
        exp_out.mkdir(parents=True, exist_ok=True)

        print(f"\n=== Experiment: {exp_name} ===", flush=True)
        print(f"cfg: {cfg_path}", flush=True)
        print(f"pretrain: {pretrain_arg or 'none'}", flush=True)
        print(f"variants: {args.variants}", flush=True)
        print(f"seeds: {args.seeds}", flush=True)
        print(f"out: {exp_out}", flush=True)

        for variant in args.variants:
            cmd = [
                sys.executable,
                "-m",
                "modifications.run_multiseed",
                "--cfg",
                cfg_path,
                "--data-root",
                args.data_root,
                "--seeds",
                *[str(s) for s in args.seeds],
                "--variant",
                variant,
                "--outdir",
                str(exp_out),
                "--imbalance",
                args.imbalance,
                "--meta-mask-prob",
                str(args.meta_mask_prob),
                "--meta-mask-type",
                args.meta_mask_type,
                "--early-fusion-channels",
                str(args.early_fusion_channels),
            ]
            if pretrain_arg is not None:
                cmd += ["--pretrain", pretrain_arg]
            else:
                cmd.append("--no-pretrained")
            if args.epochs is not None:
                cmd += ["--epochs", str(args.epochs)]
            if args.batch_size is not None:
                cmd += ["--batch-size", str(args.batch_size)]
            if args.num_workers is not None:
                cmd += ["--num-workers", str(args.num_workers)]
            if args.save_best:
                cmd.append("--save-best")
            if args.save_preds:
                cmd.append("--save-preds")
            if args.save_confusion:
                cmd.append("--save-confusion")
            if args.no_stream:
                cmd.append("--no-stream")
            if args.opts:
                cmd += ["--opts", *args.opts]

            print(f"\n--- Variant: {variant} ---", flush=True)
            subprocess.run(cmd, check=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

