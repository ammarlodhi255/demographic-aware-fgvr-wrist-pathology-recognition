from __future__ import annotations


'''
python -m modifications.train_image_only_baseline   --cfg configs/MetaFG_0_224.yaml   --data-root "/cluster/home/ammaa/Downloads/Ammars/Models/DeepMetaAware/new_split"   --outdir output/baselines   --seed 0   --model vit   --timm-pretrained   --save-best
'''

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config
from logger import create_logger
from optimizer import build_optimizer
from modifications.scheduler_utils import build_scheduler_compat
from modifications.wrist_dataset import WristFractureFolderDataset, class_counts


class _NoOpScheduler:
    def step_update(self, _num_updates: int) -> None:
        return


def _as_logits(out: torch.Tensor | Any) -> torch.Tensor:
    if isinstance(out, (tuple, list)):
        return out[0]
    if hasattr(out, "logits"):
        return out.logits
    return out


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Train image-only modern baselines (single seed)")
    p.add_argument("--cfg", type=str, required=True)
    p.add_argument("--opts", nargs="+", default=None, help="Extra yacs overrides: KEY VALUE ...")
    p.add_argument("--data-root", type=str, required=True)
    p.add_argument("--outdir", type=str, required=True)
    p.add_argument("--seed", type=int, default=0)

    p.add_argument(
        "--model",
        choices=[
            "metaformer",
            "swin_t",
            "convnext_t",
            "convnextv2_t",
            "vit",
            "alexnet",
            "efficientnetv2",
            "densenet201",
            "inceptionv3",
            "vgg16",
            "googlenet",
            "resnet50",
            "yolo11s_cls",
        ],
        required=True,
    )

    # MetaFormer-only overrides (ignored for other models).
    p.add_argument(
        "--config",
        dest="meta_config",
        type=str,
        default=None,
        help="MetaFormer only: config YAML to use instead of --cfg (e.g., configs/MetaFG_0_224.yaml).",
    )
    p.add_argument(
        "--meta-weights",
        "--meta_weights",
        dest="meta_weights",
        type=str,
        default=None,
        help="MetaFormer only: pretrained weights path to load into the MetaFG_* model.",
    )

    p.add_argument("--timm-model", type=str, default=None, help="Override timm model name directly.")
    p.add_argument("--timm-pretrained", action="store_true", help="Use timm pretrained weights (may download).")
    p.add_argument("--pretrain", type=str, default=None, help="Load weights from a local checkpoint (timm-style state dict).")

    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--save-best", action="store_true", help="Save only the best val checkpoint to best.pth.")
    p.add_argument("--eval-only", action="store_true")
    return p.parse_args()


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


def _build_transforms(img_size: int, is_train: bool):
    from timm.data import create_transform
    from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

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

    return {
        "acc": acc,
        "macro_recall": float(np.mean(per_class_recall)),
        "macro_precision": float(np.mean(per_class_precision)),
        "macro_specificity": float(np.mean(per_class_specificity)),
    }


def _load_local_pretrain(model: torch.nn.Module, path: str) -> None:
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict):
        if "model" in ckpt and isinstance(ckpt["model"], dict):
            state = ckpt["model"]
        elif "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            state = ckpt["state_dict"]
        else:
            # Could already be a raw state dict.
            state = ckpt
    else:
        state = ckpt

    # Common head keys to drop if shapes mismatch.
    for k in list(state.keys()):
        if k.endswith("head.weight") or k.endswith("head.bias") or k.endswith("fc.weight") or k.endswith("fc.bias"):
            state.pop(k, None)
    model.load_state_dict(state, strict=False)


def _timm_model_name(args: argparse.Namespace) -> str:
    if args.timm_model:
        return args.timm_model
    if args.model == "swin_t":
        return "swin_tiny_patch4_window7_224"
    if args.model == "convnext_t":
        return "convnext_tiny"
    if args.model == "convnextv2_t":
        return "convnextv2_tiny"
    if args.model == "vit":
        return "vit_base_patch16_224"
    if args.model == "alexnet":
        return "alexnet"
    if args.model == "efficientnetv2":
        # Common timm name; override with --timm-model if your timm uses a different one.
        return "tf_efficientnetv2_s"
    if args.model == "densenet201":
        return "densenet201"
    if args.model == "inceptionv3":
        return "inception_v3"
    if args.model == "vgg16":
        return "vgg16"
    if args.model == "googlenet":
        return "googlenet"
    if args.model == "resnet50":
        return "resnet50"
    raise ValueError("timm model name requested for non-timm backend")


def _build_model_torchvision(args: argparse.Namespace, num_classes: int) -> torch.nn.Module:
    try:
        from torchvision import models as tvm
    except Exception as e:
        raise RuntimeError(
            "Torchvision is required for this model, but it could not be imported.\n"
            f"Original error: {type(e).__name__}: {e}"
        ) from e

    if args.model == "alexnet":
        return tvm.alexnet(num_classes=num_classes)
    if args.model == "googlenet":
        # Disable aux logits so the forward() returns a single tensor.
        return tvm.googlenet(num_classes=num_classes, aux_logits=False)
    if args.model == "resnet50":
        return tvm.resnet50(num_classes=num_classes)
    if args.model == "vgg16":
        return tvm.vgg16(num_classes=num_classes)
    if args.model == "densenet201":
        return tvm.densenet201(num_classes=num_classes)
    if args.model == "inceptionv3":
        return tvm.inception_v3(num_classes=num_classes, aux_logits=False)

    raise ValueError(f"Unsupported torchvision model: {args.model}")


def _build_model(args: argparse.Namespace, config, num_classes: int, img_size: int) -> tuple[torch.nn.Module, dict[str, Any]]:
    if args.model == "yolo11s_cls":
        raise RuntimeError(
            "YOLO11s-cls baseline requires the 'ultralytics' package (not installed in this env). "
            "Install it (e.g., `pip install ultralytics`) and then run via the `yolo` CLI or write a wrapper."
        )

    if args.model == "metaformer":
        # Repo-native baseline (MetaFG_*), using defaults from the provided config.
        # Typical usage: --cfg configs/MetaFG_0_224.yaml
        try:
            from models import build_model as build_metafg_model

            model = build_metafg_model(config)
        except Exception:
            # Fallback: call the registered constructor directly.
            from models import MetaFG as metafg_mod

            ctor = getattr(metafg_mod, str(config.MODEL.NAME))
            model = ctor(pretrained=False, num_classes=num_classes, img_size=img_size)

        if args.pretrain:
            _load_local_pretrain(model, args.pretrain)
        return model, {"backend": "repo", "repo_model": str(config.MODEL.NAME), "timm_model": None, "torchvision_model": None}

    # If the user didn't request a specific timm model name, prefer torchvision for these
    # classic architectures (timm availability varies by version).
    if args.timm_model is None and args.model in {"alexnet", "googlenet"}:
        model = _build_model_torchvision(args, num_classes=num_classes)
        if args.pretrain:
            _load_local_pretrain(model, args.pretrain)
        return model, {"backend": "torchvision", "torchvision_model": args.model, "timm_model": None}

    import timm

    model_name = _timm_model_name(args)
    try:
        create_kwargs = dict(pretrained=bool(args.timm_pretrained), num_classes=num_classes)
        try:
            model = timm.create_model(model_name, img_size=img_size, **create_kwargs)
        except TypeError as e:
            # Some timm models (e.g., ConvNeXt/ConvNeXtV2) don't accept img_size in their constructor.
            if "img_size" in str(e):
                model = timm.create_model(model_name, **create_kwargs)
            else:
                raise
        backend_meta = {"backend": "timm", "timm_model": model_name, "torchvision_model": None}
    except Exception as e:
        # Fallback to torchvision for common torchvision-native nets.
        if args.timm_model is None and args.model in {"alexnet", "googlenet", "resnet50", "vgg16", "densenet201", "inceptionv3"}:
            model = _build_model_torchvision(args, num_classes=num_classes)
            if args.pretrain:
                _load_local_pretrain(model, args.pretrain)
            return model, {"backend": "torchvision", "torchvision_model": args.model, "timm_model": None}

        timm_ver = getattr(timm, "__version__", "unknown")
        raise RuntimeError(
            f"Failed to create timm model '{model_name}' with timm=={timm_ver}.\n"
            f"Error: {type(e).__name__}: {e}\n"
            "Try passing --timm-model with a supported name, or use a timm version that provides this architecture.\n"
            "You can list available models via: python -c \"import timm; print(timm.__version__, len(timm.list_models()), timm.list_models()[:50])\""
        ) from e

    if args.pretrain:
        _load_local_pretrain(model, args.pretrain)
    return model, backend_meta


def _save_best(path: Path, model: torch.nn.Module, epoch: int, best_acc: float, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "epoch": int(epoch), "best_acc": float(best_acc), "payload": payload}, str(path))


def main() -> int:
    args = _parse_args()
    _set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.model != "metaformer" and (args.meta_config is not None or args.meta_weights is not None):
        raise SystemExit("--config/--meta-weights are only valid with --model metaformer.")

    cfg_path_used = args.cfg
    if args.model == "metaformer":
        # Per request: always use the MetaFormer default config.
        expected = os.path.join("configs", "MetaFG_0_224.yaml")
        if args.meta_config is not None and os.path.normpath(args.meta_config) != os.path.normpath(expected):
            raise SystemExit(f"--config must be {expected} for --model metaformer (got {args.meta_config})")
        cfg_path_used = expected
        if os.path.normpath(args.cfg) != os.path.normpath(expected) and args.meta_config is None:
            print(f"[metaformer] Ignoring --cfg {args.cfg}; using {expected}", flush=True)
    elif args.meta_config is not None:
        cfg_path_used = args.meta_config

    # Parse yacs config for training hyperparams defaults.
    yacs_args = argparse.Namespace(
        cfg=cfg_path_used,
        opts=args.opts,
        batch_size=args.batch_size,
        data_path=args.data_root,
        zip=False,
        cache_mode="part",
        resume=None,
        accumulation_steps=None,
        use_checkpoint=False,
        amp_opt_level="O0",
        output=args.outdir,
        tag=f"{args.model}_seed{args.seed}",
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
        pretrain=None,
        tensorboard=False,
        local_rank=0,
    )
    config = get_config(yacs_args)

    run_dir = Path(args.outdir) / args.model / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = create_logger(output_dir=str(run_dir), dist_rank=0, name="baseline", local_rank=0)

    # LR scaling convention (world_size=1) is part of the repo's defaults (see main.py).
    # Apply it only for the repo-native MetaFormer baseline.
    if args.model == "metaformer":
        config.defrost()
        config.TRAIN.BASE_LR = float(config.TRAIN.BASE_LR) * float(config.DATA.BATCH_SIZE) / 512.0
        config.TRAIN.WARMUP_LR = float(config.TRAIN.WARMUP_LR) * float(config.DATA.BATCH_SIZE) / 512.0
        config.TRAIN.MIN_LR = float(config.TRAIN.MIN_LR) * float(config.DATA.BATCH_SIZE) / 512.0
        config.freeze()

    train_tf = _build_transforms(int(config.DATA.IMG_SIZE), is_train=True)
    eval_tf = _build_transforms(int(config.DATA.IMG_SIZE), is_train=False)

    ds_train = WristFractureFolderDataset(data_root=args.data_root, split="train", transform=train_tf)
    ds_val = WristFractureFolderDataset(data_root=args.data_root, split="val", transform=eval_tf)
    ds_test: Optional[WristFractureFolderDataset] = None
    try:
        ds_test = WristFractureFolderDataset(data_root=args.data_root, split="test", transform=eval_tf)
    except FileNotFoundError:
        ds_test = None

    num_classes = int(ds_train.num_classes)
    config.defrost()
    config.MODEL.NUM_CLASSES = num_classes
    config.freeze()

    msg = f"Dataset sizes: train={len(ds_train)} val={len(ds_val)}" + (f" test={len(ds_test)}" if ds_test else " test=N/A")
    logger.info(msg)
    print(msg, flush=True)
    logger.info(f"Train class counts: {class_counts(ds_train).tolist()}")
    logger.info(f"Val class counts: {class_counts(ds_val).tolist()}")
    if ds_test is not None:
        logger.info(f"Test class counts: {class_counts(ds_test).tolist()}")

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

    model, model_meta = _build_model(args, config, num_classes=num_classes, img_size=int(config.DATA.IMG_SIZE))
    model = model.to(device)

    if args.model == "metaformer" and args.meta_weights is not None:
        from modifications.pretrained_utils import load_pretrained_into

        config.defrost()
        config.MODEL.PRETRAINED = str(Path(args.meta_weights).resolve())
        config.freeze()
        ok = load_pretrained_into(config, model, logger, drop_first_conv=False)
        if not ok:
            raise SystemExit(f"Failed to load --meta-weights: {args.meta_weights}")
        logger.info(f"Loaded MetaFormer weights: {args.meta_weights}")
        print(f"Loaded MetaFormer weights: {args.meta_weights}", flush=True)

    if args.model in {"swin_t", "convnext_t", "convnextv2_t"}:
        # Requested baseline setting: Adam with lr=1e-3 (no LR schedule unless you add one explicitly).
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        lr_scheduler = _NoOpScheduler()
        logger.info("Optimizer override: Adam lr=1e-3 (no LR schedule)")
        print("Optimizer override: Adam lr=1e-3 (no LR schedule)", flush=True)
    else:
        # MetaFormer baseline uses repo defaults; other baselines use repo optimizer defaults unless overridden via --opts.
        optimizer = build_optimizer(config, model)
        lr_scheduler = build_scheduler_compat(config, optimizer, len(dl_train))
        logger.info(f"Optimizer: {config.TRAIN.OPTIMIZER.NAME} lr={optimizer.param_groups[0]['lr']}")
        print(f"Optimizer: {config.TRAIN.OPTIMIZER.NAME} lr={optimizer.param_groups[0]['lr']}", flush=True)

    criterion = torch.nn.CrossEntropyLoss()

    @torch.no_grad()
    def evaluate(data_loader) -> dict[str, float]:
        model.eval()
        y_true: list[int] = []
        y_pred: list[int] = []
        for images, targets, _meta, _paths in data_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = _as_logits(model(images))
            preds = torch.argmax(logits, dim=1)
            y_true.extend(targets.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
        cm = _confusion_matrix(num_classes, np.asarray(y_true), np.asarray(y_pred))
        return _metrics_from_cm(cm)

    metrics: dict[str, Any] = {}
    if args.eval_only:
        metrics["val"] = evaluate(dl_val)
        if dl_test is not None:
            metrics["test"] = evaluate(dl_test)
    else:
        best_acc = -1.0
        best_epoch = -1
        best_state = None
        start = time.time()
        for epoch in range(int(config.TRAIN.EPOCHS)):
            model.train()
            loss_sum = 0.0
            loss_n = 0
            for step, (images, targets, _meta, _paths) in enumerate(dl_train):
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                logits = _as_logits(model(images))
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                lr_scheduler.step_update(epoch * len(dl_train) + step)
                loss_sum += float(loss.detach().cpu().item())
                loss_n += 1

            val_m = evaluate(dl_val)
            train_loss = (loss_sum / max(loss_n, 1)) if loss_n else 0.0
            msg = f"Epoch {epoch+1}/{int(config.TRAIN.EPOCHS)} train_loss={train_loss:.4f} val_acc={val_m['acc']:.4f} best={best_acc:.4f}"
            logger.info(msg)
            print(msg, flush=True)

            if val_m["acc"] > best_acc:
                best_acc = float(val_m["acc"])
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                if args.save_best:
                    payload = {
                        "seed": args.seed,
                        "model": args.model,
                        "timm_model": args.timm_model,
                        "cfg": cfg_path_used,
                        "meta_config": args.meta_config,
                        "meta_weights": args.meta_weights,
                        **model_meta,
                    }
                    _save_best(run_dir / "best.pth", model, epoch, best_acc, payload)

        if best_state is not None:
            model.load_state_dict(best_state, strict=False)
        metrics["val"] = evaluate(dl_val)
        if dl_test is not None:
            metrics["test"] = evaluate(dl_test)
        metrics["best_epoch"] = int(best_epoch)
        metrics["train_seconds"] = float(time.time() - start)

    payload = {
        "seed": int(args.seed),
        "model": args.model,
        "timm_model": args.timm_model,
        "timm_pretrained": bool(args.timm_pretrained),
        "pretrain": args.pretrain,
        "meta_config": args.meta_config,
        "meta_weights": args.meta_weights,
        "run_dir": str(run_dir),
        "metrics": metrics,
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
