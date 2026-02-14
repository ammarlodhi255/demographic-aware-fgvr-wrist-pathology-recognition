from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Analyze failure cases for a MetaFormer/MetaFG checkpoint")

    run = p.add_argument_group("Run Eval (optional)")
    run.add_argument("--cfg", type=str, default=None, help="Config YAML (used when running eval).")
    run.add_argument("--data-root", type=str, default=None, help="Dataset root with train/val/test splits.")
    run.add_argument("--variant", type=str, default="token_fusion", choices=["token_fusion", "late_fusion", "early_fusion", "image_only"])
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--weights", type=str, default=None, help="Checkpoint path (.pth) to evaluate (passed via --opts MODEL.RESUME).")
    run.add_argument("--outdir", type=str, default=None, help="Output root for eval; analysis files are written here too.")
    run.add_argument("--eval-opts", nargs="+", default=None, help="Extra yacs overrides passed to train_eval via --opts.")
    run.add_argument("--no-run", action="store_true", help="Skip running eval; analyze existing preds CSV instead.")

    inp = p.add_argument_group("Inputs (analysis)")
    inp.add_argument("--preds-csv", type=str, default=None, help="Path to *_preds.csv (if already computed).")
    inp.add_argument("--split", type=str, default="test", choices=["test", "val"], help="Which split to analyze.")

    out = p.add_argument_group("Outputs")
    out.add_argument("--report-dir", type=str, default=None, help="Where to write analysis outputs (default: eval run dir or preds csv dir).")
    out.add_argument("--topk", type=int, default=20, help="How many examples to list for top errors / uncertain correct.")
    out.add_argument("--age-bins", type=str, default="0,5,10,15,20", help="Comma-separated bin edges for age (normalized from filename).")

    return p.parse_args()


def _read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with open(path, "r", newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return list(r)


def _write_csv_rows(path: str | Path, rows: list[dict[str, Any]], *, fieldnames: list[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})


def _parse_age_gender_from_path(path: str) -> tuple[Optional[float], Optional[int]]:
    """
    Matches dataset naming convention used in this repo: ..._<gender><age>.png or ..._<gender><age0>-<...>.png
    Returns:
      - age_norm in [0,1] (age / 19.0), or None
      - gender as 1 for M, 0 for F, or None
    """
    name = os.path.basename(path)
    stem, _ext = os.path.splitext(name)
    suffix = stem.split("_")[-1]
    if "-" in suffix:
        suffix = suffix.split("-")[0]
    try:
        gender_c = suffix[0].upper()
        age = int(suffix[1:])
        gender = 1 if gender_c == "M" else 0 if gender_c == "F" else None
        return float(age) / 19.0, gender
    except Exception:
        return None, None


def _confusion_matrix(num_classes: int, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        cm[int(t), int(p)] += 1
    return cm


def _per_class_metrics(cm: np.ndarray) -> list[dict[str, Any]]:
    total = int(cm.sum())
    num_classes = int(cm.shape[0])
    rows: list[dict[str, Any]] = []
    for i in range(num_classes):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(total - (tp + fn + fp))
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        rows.append(
            {
                "class": i,
                "support": int(cm[i, :].sum()),
                "precision": float(precision),
                "recall": float(recall),
                "specificity": float(specificity),
            }
        )
    return rows


def _top_confusions(cm: np.ndarray, *, topk: int) -> list[dict[str, Any]]:
    num_classes = int(cm.shape[0])
    pairs: list[tuple[int, int, int]] = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i == j:
                continue
            c = int(cm[i, j])
            if c:
                pairs.append((i, j, c))
    pairs.sort(key=lambda x: x[2], reverse=True)
    out = []
    for i, j, c in pairs[: int(topk)]:
        out.append({"y_true": int(i), "y_pred": int(j), "count": int(c)})
    return out


@dataclass(frozen=True)
class _PredRow:
    path: str
    y_true: int
    y_pred: int
    conf: float
    age_norm: Optional[float]
    gender: Optional[int]


def _load_preds(path: str | Path) -> list[_PredRow]:
    rows = _read_csv_rows(path)
    out: list[_PredRow] = []
    for r in rows:
        p = str(r.get("path", ""))
        y_true = int(float(r.get("y_true", "0") or 0))
        y_pred = int(float(r.get("y_pred", "0") or 0))
        conf = float(r.get("conf", "nan"))
        age_norm, gender = _parse_age_gender_from_path(p)
        out.append(_PredRow(path=p, y_true=y_true, y_pred=y_pred, conf=conf, age_norm=age_norm, gender=gender))
    return out


def _age_bin_edges(spec: str) -> list[float]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    edges = [float(p) / 19.0 if float(p) > 1.0 else float(p) for p in parts]
    if len(edges) < 2:
        return [0.0, 1.0]
    return edges


def _subgroup_metrics(rows: list[_PredRow], *, age_edges: list[float]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def _acc(sub: list[_PredRow]) -> float:
        if not sub:
            return float("nan")
        return float(np.mean([1.0 if r.y_true == r.y_pred else 0.0 for r in sub]))

    # Gender groups
    for label, gval in [("gender=F", 0), ("gender=M", 1), ("gender=unknown", None)]:
        sub = [r for r in rows if r.gender == gval] if gval is not None else [r for r in rows if r.gender is None]
        out.append({"group": label, "n": len(sub), "acc": _acc(sub)})

    # Age bins
    for i in range(len(age_edges) - 1):
        lo, hi = float(age_edges[i]), float(age_edges[i + 1])
        sub = [r for r in rows if r.age_norm is not None and (lo <= float(r.age_norm) < hi)]
        out.append({"group": f"age_norm[{lo:.3f},{hi:.3f})", "n": len(sub), "acc": _acc(sub)})

    # Combined (gender x age bin), only for known gender
    for gval, glabel in [(0, "F"), (1, "M")]:
        for i in range(len(age_edges) - 1):
            lo, hi = float(age_edges[i]), float(age_edges[i + 1])
            sub = [r for r in rows if r.gender == gval and r.age_norm is not None and (lo <= float(r.age_norm) < hi)]
            out.append({"group": f"gender={glabel},age_norm[{lo:.3f},{hi:.3f})", "n": len(sub), "acc": _acc(sub)})

    return out


def _run_eval_and_find_run_dir(args: argparse.Namespace) -> Path:
    if not args.cfg or not args.data_root or not args.weights or not args.outdir:
        raise SystemExit("--cfg, --data-root, --weights, and --outdir are required unless --no-run and --preds-csv are used.")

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
        "--seed",
        str(args.seed),
        "--outdir",
        args.outdir,
        "--eval-only",
        "--no-pretrained",
        "--save-preds",
        "--save-confusion",
        "--opts",
        "MODEL.RESUME",
        args.weights,
    ]
    if args.eval_opts:
        cmd += ["--opts", *args.eval_opts]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"train_eval failed (rc={proc.returncode}).\nstdout:\n{proc.stdout}\n\nstderr:\n{proc.stderr}\n")

    last_json = None
    for line in proc.stdout.splitlines()[::-1]:
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            last_json = line
            break
    if last_json:
        payload = json.loads(last_json)
        run_dir = payload.get("run_dir")
        if run_dir:
            return Path(run_dir)

    # Fallback: locate the newest metrics.json under outdir.
    out_root = Path(args.outdir)
    candidates = sorted(out_root.rglob("metrics.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise SystemExit(f"Could not locate metrics.json under {out_root}")
    return candidates[0].parent


def _pick_preds_csv(run_dir: Path, split: str) -> Path:
    preferred = run_dir / f"{split}_preds.csv"
    if preferred.exists():
        return preferred
    if split == "test":
        fallback = run_dir / "val_preds.csv"
        if fallback.exists():
            return fallback
    raise FileNotFoundError(f"Missing preds CSV for split={split} under {run_dir}")


def main() -> int:
    args = _parse_args()

    run_dir: Optional[Path] = None
    preds_csv: Optional[Path] = Path(args.preds_csv) if args.preds_csv else None
    if not args.no_run:
        run_dir = _run_eval_and_find_run_dir(args)
        preds_csv = _pick_preds_csv(run_dir, args.split)
    elif preds_csv is None:
        raise SystemExit("Provide --preds-csv or omit --no-run to run evaluation.")

    preds_csv = preds_csv.resolve()
    run_dir = run_dir or preds_csv.parent

    report_dir = Path(args.report_dir).resolve() if args.report_dir else run_dir
    report_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_preds(preds_csv)
    y_true = np.asarray([r.y_true for r in rows], dtype=np.int64)
    y_pred = np.asarray([r.y_pred for r in rows], dtype=np.int64)
    conf = np.asarray([r.conf for r in rows], dtype=np.float32)

    num_classes = int(max(int(y_true.max(initial=0)), int(y_pred.max(initial=0))) + 1)
    cm = _confusion_matrix(num_classes, y_true, y_pred)
    acc = float(np.mean(y_true == y_pred)) if len(rows) else 0.0

    # Top errors and uncertain correct.
    errors = [r for r in rows if r.y_true != r.y_pred and np.isfinite(r.conf)]
    correct = [r for r in rows if r.y_true == r.y_pred and np.isfinite(r.conf)]
    errors_sorted = sorted(errors, key=lambda r: float(r.conf), reverse=True)
    correct_sorted = sorted(correct, key=lambda r: float(r.conf))

    topk = int(args.topk)
    top_errors = errors_sorted[:topk]
    uncertain_correct = correct_sorted[:topk]

    def _case_row(r: _PredRow) -> dict[str, Any]:
        return {
            "path": r.path,
            "y_true": int(r.y_true),
            "y_pred": int(r.y_pred),
            "conf": float(r.conf),
            "age_norm": None if r.age_norm is None else float(r.age_norm),
            "gender": r.gender,
        }

    per_class = _per_class_metrics(cm)
    confusions = _top_confusions(cm, topk=10)
    age_edges = _age_bin_edges(args.age_bins)
    subgroups = _subgroup_metrics(rows, age_edges=age_edges)

    summary = {
        "preds_csv": str(preds_csv),
        "run_dir": str(run_dir),
        "n": int(len(rows)),
        "num_classes": int(num_classes),
        "acc": float(acc),
        "conf_mean": float(np.nanmean(conf)) if conf.size else float("nan"),
        "conf_median": float(np.nanmedian(conf)) if conf.size else float("nan"),
        "age_bin_edges_norm": age_edges,
    }

    out_json = {
        "summary": summary,
        "top_confusions": confusions,
        "top_errors": [_case_row(r) for r in top_errors],
        "uncertain_correct": [_case_row(r) for r in uncertain_correct],
        "per_class": per_class,
        "subgroups": subgroups,
    }
    (report_dir / "failure_report.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Write CSV artifacts for easy sorting in Excel.
    _write_csv_rows(
        report_dir / "top_errors.csv",
        [_case_row(r) for r in top_errors],
        fieldnames=["path", "y_true", "y_pred", "conf", "age_norm", "gender"],
    )
    _write_csv_rows(
        report_dir / "uncertain_correct.csv",
        [_case_row(r) for r in uncertain_correct],
        fieldnames=["path", "y_true", "y_pred", "conf", "age_norm", "gender"],
    )
    _write_csv_rows(
        report_dir / "per_class_metrics.csv",
        per_class,
        fieldnames=["class", "support", "precision", "recall", "specificity"],
    )
    _write_csv_rows(
        report_dir / "subgroup_metrics.csv",
        subgroups,
        fieldnames=["group", "n", "acc"],
    )

    # Markdown summary for paper drafting.
    md_lines = [
        "# Failure Case Analysis",
        "",
        f"- preds: `{preds_csv}`",
        f"- n: `{summary['n']}` | acc: `{summary['acc']:.4f}`",
        f"- confidence: mean `{summary['conf_mean']:.4f}` | median `{summary['conf_median']:.4f}`",
        "",
        "## Top confusions (count)",
    ]
    for c in confusions:
        md_lines.append(f"- y_true={c['y_true']} → y_pred={c['y_pred']}: {c['count']}")
    md_lines += [
        "",
        "## Top confident errors",
        f"See `{(report_dir / 'top_errors.csv').name}`",
        "",
        "## Most uncertain correct predictions",
        f"See `{(report_dir / 'uncertain_correct.csv').name}`",
        "",
        "## Subgroup metrics",
        f"See `{(report_dir / 'subgroup_metrics.csv').name}`",
        "",
    ]
    (report_dir / "failure_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"Wrote report to {report_dir}")
    print(f"- {report_dir / 'failure_report.md'}")
    print(f"- {report_dir / 'failure_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

