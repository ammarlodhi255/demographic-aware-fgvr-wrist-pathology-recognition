from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Train YOLO11s-cls baseline (Ultralytics)")
    p.add_argument("--data-root", required=True, help="Dataset root with train/val(/test) class folders.")
    p.add_argument("--outdir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--weights", type=str, default="yolo11s-cls.pt", help="YOLO classification weights (local path recommended).")
    p.add_argument("--device", type=str, default=None, help="e.g. 0,1 or cpu; leave empty for ultralytics default.")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise SystemExit(
            "Missing dependency: ultralytics.\n"
            "Install it (offline wheel or pip) and rerun:\n"
            "  pip install ultralytics\n"
            f"Original import error: {type(e).__name__}: {e}"
        )

    run_dir = Path(args.outdir) / "yolo11s_cls" / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    train_kwargs: dict[str, Any] = dict(
        data=args.data_root,
        epochs=int(args.epochs),
        imgsz=int(args.imgsz),
        batch=int(args.batch),
        workers=int(args.workers),
        seed=int(args.seed),
        project=str(run_dir.parent),
        name=run_dir.name,
        optimizer="Adam",
        lr0=1e-3,
    )
    if args.device:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)

    # Ultralytics returns its own metrics; keep them as-is.
    metrics: dict[str, Any] = {"train": str(results)}

    def _val(split: str) -> Optional[dict[str, Any]]:
        try:
            r = model.val(data=args.data_root, split=split)
        except TypeError:
            # Older ultralytics may not support split kwarg for classification.
            if split != "val":
                return None
            r = model.val(data=args.data_root)
        return {"raw": str(r)}

    metrics["val"] = _val("val")
    metrics["test"] = _val("test")

    payload = {
        "seed": int(args.seed),
        "weights": args.weights,
        "run_dir": str(run_dir),
        "metrics": metrics,
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
