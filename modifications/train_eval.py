from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import time
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from timm.data import create_transform
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config
from logger import create_logger
from optimizer import build_optimizer

from modifications.model_variants import VariantConfig, build_model
from modifications.pretrained_utils import load_pretrained_into
from modifications.scheduler_utils import build_scheduler_compat
from modifications.wrist_dataset import WristFractureFolderDataset, class_counts


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Reviewer-response training/eval (standalone)")
    p.add_argument("--cfg", type=str, required=True, help="Path to existing YAML config")
    p.add_argument("--opts", nargs="+", default=None, help="yacs overrides: KEY VALUE ...")

    p.add_argument("--data-root", type=str, required=True, help="Dataset root with train/val/test splits")
    p.add_argument("--variant", type=str, choices=["token_fusion", "late_fusion", "early_fusion", "image_only"], required=True)
    p.add_argument("--fusion-mode", type=str, choices=["add", "concat"], default="concat")
    p.add_argument("--early-fusion-channels", type=int, default=8, help="Only for early_fusion; metadata channels concatenated to RGB.")

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", type=str, required=True, help="Output root for this run")

    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)

    p.add_argument("--imbalance", type=str, choices=["none", "loss_weight"], default="none")
    p.add_argument("--meta-mask-prob", type=float, default=0.0)
    p.add_argument("--meta-mask-type", type=str, choices=["constant", "linear"], default="constant")
    p.add_argument(
        "--meta-ablation",
        type=str,
        default="none",
        choices=["none", "age_only", "gender_only", "age_gender"],
        help="Ablate metadata features by zeroing them: age_only => zero gender, gender_only => zero age; age_gender/none => use both.",
    )

    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--save-preds", action="store_true", help="Write per-sample predictions CSV")
    p.add_argument("--save-confusion", action="store_true", help="Write confusion matrix CSV")
    p.add_argument("--save-best", action="store_true", help="Save best checkpoint by val acc")
    p.add_argument("--no-pretrained", action="store_true", help="Do not load config.MODEL.PRETRAINED")
    p.add_argument("--pretrain", type=str, default=None, help="Pretrained checkpoint path (maps to config.MODEL.PRETRAINED).")
    p.add_argument("--resume", type=str, default=None, help="Checkpoint to evaluate/resume (maps to config.MODEL.RESUME).")
    return p.parse_args()


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


def _build_transforms(img_size: int, is_train: bool):
    if is_train:
        return create_transform(
            input_size=img_size,
            is_training=True,
            color_jitter=0.4,
            auto_augment="rand-m9-mstd0.5-inc1",
            re_prob=0.25,
            re_mode="pixel",
            re_count=1,
            interpolation="bicubic",
        )
    # Eval
    from torchvision import transforms

    size = int((256 / 224) * img_size)
    return transforms.Compose(
        [
            transforms.Resize(size),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
        ]
    )


@torch.no_grad()
def _confusion_matrix(num_classes: int, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def _metrics_from_cm(cm: np.ndarray) -> dict[str, float]:
    # Per-class: sensitivity/recall, specificity, precision.
    num_classes = cm.shape[0]
    total = cm.sum()
    acc = float(np.trace(cm) / total) if total else 0.0

    per_class_recall = []
    per_class_precision = []
    per_class_specificity = []

    for i in range(num_classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - (tp + fn + fp)
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        per_class_recall.append(float(recall))
        per_class_precision.append(float(precision))
        per_class_specificity.append(float(specificity))

    macro_recall = float(np.mean(per_class_recall))
    macro_precision = float(np.mean(per_class_precision))
    macro_specificity = float(np.mean(per_class_specificity))
    return {
        "acc": acc,
        "macro_recall": macro_recall,
        "macro_precision": macro_precision,
        "macro_specificity": macro_specificity,
    }


def _write_confusion_csv(path: str | Path, cm: np.ndarray) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for row in cm.tolist():
            w.writerow(row)


def _write_preds_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _build_run_config(args: argparse.Namespace, base_cfg) -> VariantConfig:
    img_size = int(base_cfg.DATA.IMG_SIZE)
    num_classes = int(base_cfg.MODEL.NUM_CLASSES)
    meta_dims = list(getattr(base_cfg.MODEL, "META_DIMS", []))
    extra_token_num = int(getattr(base_cfg.MODEL, "EXTRA_TOKEN_NUM", 1))
    if not meta_dims:
        meta_dims = [2]
        extra_token_num = 1 + len(meta_dims)

    # This modifications dataset provides exactly 2 metadata features: [age_norm, gender].
    if int(sum(meta_dims)) != 2:
        raise ValueError(
            f"Config MODEL.META_DIMS sums to {sum(meta_dims)} but wrist dataset provides 2 features "
            f"(age_norm, gender). Set MODEL.META_DIMS: [1,1] (two tokens) or [2] (one token)."
        )

    if args.variant == "token_fusion":
        model_name = base_cfg.MODEL.NAME  # expects a MetaFG_meta_* name in YAML
    elif args.variant == "image_only":
        # Convert MetaFG_meta_* -> MetaFG_* if possible, else keep as-is.
        model_name = base_cfg.MODEL.NAME.replace("MetaFG_meta_", "MetaFG_")
    else:
        # late/early fusion use image backbone
        model_name = base_cfg.MODEL.NAME.replace("MetaFG_meta_", "MetaFG_")

    return VariantConfig(
        variant=args.variant,
        model_name=model_name,
        num_classes=num_classes,
        img_size=img_size,
        meta_dims=meta_dims,
        extra_token_num=extra_token_num,
        meta_mask_prob=float(args.meta_mask_prob),
        meta_mask_type=str(args.meta_mask_type),
        fusion_mode=args.fusion_mode,
        early_fusion_channels=int(args.early_fusion_channels),
    )

def _save_best_checkpoint(
    *,
    path: Path,
    model: torch.nn.Module,
    epoch: int,
    best_acc: float,
    config_dump: str,
    variant_cfg: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "best_acc": float(best_acc),
            "epoch": int(epoch),
            "config": config_dump,
            "variant_cfg": variant_cfg,
        },
        str(path),
    )


def main() -> int:
    args = _parse_args()

    # Compatibility: allow passing a pretrained path via `--opts MODEL.PRETRAINED <path>`.
    # yacs will reject it because MODEL.PRETRAINED is a bool in the base schema, but
    # `config.update_config` already supports setting it via `args.pretrain`.
    if args.opts:
        rewritten_opts: list[str] = []
        i = 0
        while i < len(args.opts):
            k = args.opts[i]
            if k == "MODEL.PRETRAINED":
                if i + 1 >= len(args.opts):
                    raise ValueError("Missing value after --opts MODEL.PRETRAINED")
                args.pretrain = args.opts[i + 1]
                i += 2
                continue
            rewritten_opts.append(k)
            i += 1
        args.opts = rewritten_opts if rewritten_opts else None

    resume_from_opts = False
    if args.opts:
        # `yacs` expects flat KEY VALUE pairs; detect presence of MODEL.RESUME to decide whether to load it.
        for i in range(0, len(args.opts) - 1, 2):
            if args.opts[i] == "MODEL.RESUME":
                resume_from_opts = True
                break

    # Parse the existing yacs config, but write outputs into modifications folder.
    yacs_args = argparse.Namespace(
        cfg=args.cfg,
        opts=args.opts,
        batch_size=args.batch_size,
        data_path=args.data_root,
        zip=False,
        cache_mode="part",
        resume=args.resume,
        accumulation_steps=None,
        use_checkpoint=False,
        amp_opt_level="O0",
        output=args.outdir,
        tag=f"{args.variant}_seed{args.seed}",
        eval=args.eval_only,
        throughput=False,
        num_workers=args.num_workers,
        lr=None,
        weight_decay=None,
        min_lr=None,
        warmup_lr=None,
        epochs=args.epochs,
        warmup_epochs=None,
        dataset=None,
        lr_scheduler_name=None,
        pretrain=args.pretrain,
        tensorboard=False,
        local_rank=0,
    )
    config = get_config(yacs_args)

    run_dir = Path(config.OUTPUT)
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = create_logger(output_dir=str(run_dir), dist_rank=0, name="modifications", local_rank=0)

    _set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Match the repo's LR scaling convention (world_size=1 here).
    config.defrost()
    config.TRAIN.BASE_LR = float(config.TRAIN.BASE_LR) * float(config.DATA.BATCH_SIZE) / 512.0
    config.TRAIN.WARMUP_LR = float(config.TRAIN.WARMUP_LR) * float(config.DATA.BATCH_SIZE) / 512.0
    config.TRAIN.MIN_LR = float(config.TRAIN.MIN_LR) * float(config.DATA.BATCH_SIZE) / 512.0
    config.freeze()

    train_tf = _build_transforms(int(config.DATA.IMG_SIZE), is_train=True)
    val_tf = _build_transforms(int(config.DATA.IMG_SIZE), is_train=False)

    ds_train = WristFractureFolderDataset(data_root=args.data_root, split="train", transform=train_tf)
    ds_val = WristFractureFolderDataset(data_root=args.data_root, split="val", transform=val_tf)
    ds_test = None
    try:
        ds_test = WristFractureFolderDataset(data_root=args.data_root, split="test", transform=val_tf)
    except FileNotFoundError:
        ds_test = None

    # Override NUM_CLASSES from dataset if needed.
    num_classes = int(ds_train.num_classes)
    config.defrost()
    config.MODEL.NUM_CLASSES = num_classes
    config.freeze()

    dl_train = torch.utils.data.DataLoader(
        ds_train,
        batch_size=int(config.DATA.BATCH_SIZE),
        shuffle=True,
        num_workers=int(config.DATA.NUM_WORKERS),
        pin_memory=True,
        drop_last=True,
    )
    dl_val = torch.utils.data.DataLoader(
        ds_val,
        batch_size=int(config.DATA.BATCH_SIZE),
        shuffle=False,
        num_workers=int(config.DATA.NUM_WORKERS),
        pin_memory=True,
        drop_last=False,
    )
    dl_test = None
    if ds_test is not None:
        dl_test = torch.utils.data.DataLoader(
            ds_test,
            batch_size=int(config.DATA.BATCH_SIZE),
            shuffle=False,
            num_workers=int(config.DATA.NUM_WORKERS),
            pin_memory=True,
            drop_last=False,
        )

    variant_cfg = _build_run_config(args, config)

    # Print dataset sizes (sanity check).
    train_counts = class_counts(ds_train).tolist()
    val_counts = class_counts(ds_val).tolist()
    test_counts = class_counts(ds_test).tolist() if ds_test is not None else None
    msg = (
        f"Dataset sizes: train={len(ds_train)} val={len(ds_val)}"
        + (f" test={len(ds_test)}" if ds_test is not None else " test=N/A")
    )
    logger.info(msg)
    print(msg, flush=True)
    logger.info(f"Train class counts: {train_counts}")
    logger.info(f"Val class counts: {val_counts}")
    if test_counts is not None:
        logger.info(f"Test class counts: {test_counts}")

    model = build_model(variant_cfg).to(device)
    if any(k in variant_cfg.model_name.lower() for k in ("swin", "convnext")):
        config.defrost()
        config.TRAIN.OPTIMIZER.NAME = "adam"
        config.TRAIN.BASE_LR = 1e-3
        config.freeze()
        logger.info(f"Override optimizer for {variant_cfg.model_name}: Adam lr=1e-3")
    optimizer = build_optimizer(config, model)
    lr_scheduler = build_scheduler_compat(config, optimizer, len(dl_train))

    if not args.no_pretrained:
        # For wrapper variants (late/early), load into the internal image backbone.
        target = model.backbone if hasattr(model, "backbone") else model
        ok = load_pretrained_into(config, target, logger, drop_first_conv=(args.variant == "early_fusion"))
        if not ok:
            logger.info("Pretrained load skipped (no checkpoint or not found).")

    # Match main.py behavior: if a resume checkpoint is specified, load it into the model.
    should_load_resume = bool(args.resume) or bool(resume_from_opts)
    resume_path = str(getattr(config.MODEL, "RESUME", "") or "")
    if should_load_resume and resume_path:
        ckpt_p = Path(resume_path)
        if ckpt_p.exists():
            logger.info(f"Loading resume checkpoint: {ckpt_p}")
            ckpt = torch.load(str(ckpt_p), map_location="cpu")
            state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
            msg = model.load_state_dict(state, strict=False)
            logger.info(f"Resume load: {msg}")
        else:
            logger.info(f"Resume checkpoint not found, skipped: {ckpt_p}")

    # Loss (optional class weighting).
    class_weight = None
    if args.imbalance == "loss_weight":
        counts = class_counts(ds_train).astype(np.float64)
        weights = (counts.sum() / np.maximum(counts, 1.0))
        weights = weights / weights.mean()
        class_weight = torch.tensor(weights, dtype=torch.float32, device=device)
        logger.info(f"Using class-weighted CE, counts={counts.tolist()}, weights={weights.tolist()}")

    criterion = torch.nn.CrossEntropyLoss(weight=class_weight)

    def apply_meta_ablation(meta: torch.Tensor) -> torch.Tensor:
        if args.meta_ablation in ("none", "age_gender"):
            return meta
        meta = meta.clone()
        if args.meta_ablation == "age_only":
            meta[:, 1] = 0.0
        elif args.meta_ablation == "gender_only":
            meta[:, 0] = 0.0
        else:
            raise ValueError(f"Unknown meta_ablation: {args.meta_ablation}")
        return meta

    def evaluate(split_name: str, data_loader):
        model.eval()
        y_true: list[int] = []
        y_pred: list[int] = []
        pred_rows: list[dict[str, Any]] = []

        for images, targets, meta, paths in data_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            meta = meta.to(device, non_blocking=True)
            meta = apply_meta_ablation(meta)

            logits = model(images, meta) if args.variant != "image_only" else model(images)
            preds = torch.argmax(logits, dim=1)

            y_true.extend(targets.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

            if args.save_preds:
                probs = torch.softmax(logits, dim=1)
                conf = torch.max(probs, dim=1).values
                for pth, t, p, c in zip(paths, targets.cpu().tolist(), preds.cpu().tolist(), conf.cpu().tolist()):
                    pred_rows.append({"path": pth, "y_true": int(t), "y_pred": int(p), "conf": float(c)})

        cm = _confusion_matrix(num_classes, np.asarray(y_true), np.asarray(y_pred))
        m = _metrics_from_cm(cm)
        if args.save_confusion:
            _write_confusion_csv(run_dir / f"{split_name}_confusion.csv", cm)
        if args.save_preds:
            _write_preds_csv(run_dir / f"{split_name}_preds.csv", pred_rows)
        return m

    metrics = {}

    if args.eval_only:
        metrics["val"] = evaluate("val", dl_val)
        if dl_test is not None:
            metrics["test"] = evaluate("test", dl_test)
    else:
        best_acc = -1.0
        best_epoch = -1
        best_state = None
        start = time.time()
        for epoch in range(int(config.TRAIN.EPOCHS)):
            model.train()
            # Needed for MetaFG_Meta's linear masking schedule.
            if hasattr(model, "cur_epoch"):
                model.cur_epoch = epoch
            if hasattr(model, "total_epoch"):
                model.total_epoch = int(config.TRAIN.EPOCHS)
            loss_sum = 0.0
            loss_n = 0
            for step, (images, targets, meta, _paths) in enumerate(dl_train):
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                meta = meta.to(device, non_blocking=True)
                meta = apply_meta_ablation(meta)

                optimizer.zero_grad(set_to_none=True)
                logits = model(images, meta) if args.variant != "image_only" else model(images)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                lr_scheduler.step_update(epoch * len(dl_train) + step)
                loss_sum += float(loss.detach().cpu().item())
                loss_n += 1

            val_m = evaluate("val", dl_val)
            if val_m["acc"] > best_acc:
                best_acc = val_m["acc"]
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                if args.save_best:
                    # Overwrite a single best checkpoint file (no per-epoch checkpoint spam).
                    _save_best_checkpoint(
                        path=run_dir / "best.pth",
                        model=model,
                        epoch=epoch,
                        best_acc=best_acc,
                        config_dump=config.dump(),
                        variant_cfg=asdict(variant_cfg),
                    )
            train_loss = (loss_sum / max(loss_n, 1)) if loss_n else 0.0
            msg = f"Epoch {epoch+1}/{int(config.TRAIN.EPOCHS)} train_loss={train_loss:.4f} val_acc={val_m['acc']:.4f} best={best_acc:.4f}"
            logger.info(msg)
            print(msg, flush=True)

        if best_state is not None:
            model.load_state_dict(best_state, strict=False)
        metrics["val"] = evaluate("val", dl_val)
        if dl_test is not None:
            metrics["test"] = evaluate("test", dl_test)
        metrics["train_seconds"] = float(time.time() - start)
        metrics["best_epoch"] = int(best_epoch)

    payload = {
        "seed": int(args.seed),
        "variant": args.variant,
        "run_dir": str(run_dir),
        "variant_cfg": asdict(variant_cfg),
        "metrics": metrics,
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
