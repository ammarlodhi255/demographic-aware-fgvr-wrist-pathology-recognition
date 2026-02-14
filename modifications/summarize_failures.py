from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Summarize misclassifications from *_preds.csv")
    p.add_argument("--preds-csv", required=True, help="Path to val_preds.csv produced by train_eval.py")
    p.add_argument("--topk", type=int, default=50, help="Number of highest-confidence errors to list")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    rows = []
    with open(args.preds_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            r["y_true"] = int(r["y_true"])
            r["y_pred"] = int(r["y_pred"])
            r["conf"] = float(r["conf"])
            rows.append(r)

    errors = [r for r in rows if r["y_true"] != r["y_pred"]]
    errors.sort(key=lambda r: r["conf"], reverse=True)
    topk = errors[: args.topk]

    out_path = Path(args.preds_csv).with_suffix("").as_posix() + f"_top{args.topk}_errors.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "y_true", "y_pred", "conf"])
        w.writeheader()
        w.writerows(topk)

    print(f"Total samples: {len(rows)}")
    print(f"Total errors: {len(errors)}")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
