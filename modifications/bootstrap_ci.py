from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

'''
python -m modifications.bootstrap_ci --data-root "/cluster/home/ammaa/Downloads/Ammars/Models/DeepMetaAware/new_split" --split test --weights "output/baselines/**/best.pth" --bootstraps 2000 --seed 0 --out output/bootstrap_ci/baselines.json
'''

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Bootstrap 95% CI for test accuracy (no retraining)")
    p.add_argument("--data-root", type=str, required=True, help="Dataset root with train/val/test class folders.")
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--weights", type=str, nargs="+", required=True, help="Checkpoint paths (.pth/.pt) or globs.")
    p.add_argument("--out", type=str, default=None, help="Optional JSON output path (writes list of results).")

    p.add_argument("--backend", type=str, default="auto", choices=["auto", "metafg", "repo", "timm", "torchvision", "yolo"])
    p.add_argument("--timm-model", type=str, default=None, help="timm model name (if checkpoint doesn't embed it).")
    p.add_argument("--cfg", type=str, default=None, help="Config YAML path (used for --backend repo if checkpoint doesn't embed it).")
    p.add_argument("--repo-model", type=str, default=None, help="Repo model name like MetaFG_0 (used for --backend repo if needed).")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default=None, help="cuda, cuda:0, cpu; default auto.")

    p.add_argument("--bootstraps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _expand_globs(patterns: list[str]) -> list[str]:
    out: list[str] = []
    for p in patterns:
        if any(ch in p for ch in ["*", "?", "["]):
            out.extend([str(x) for x in sorted(Path().glob(p))])
        else:
            out.append(p)
    # de-dup while preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for p in out:
        if p not in seen:
            uniq.append(p)
            seen.add(p)
    return uniq


def _infer_device(arg: Optional[str]) -> torch.device:
    if arg:
        return torch.device(arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_eval_transform(img_size: int):
    from torchvision import transforms

    size = int((256 / 224) * img_size)
    return transforms.Compose(
        [
            transforms.Resize(size),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def _parse_meta_from_filename(path: str) -> np.ndarray:
    """
    Best-effort parser for filenames ending in ..._<gender><age>.png or ..._<gender><age>-<...>.png
    Example: foo_bar_M12.png or foo_bar_F9-xyz.png
    Returns: [age_norm, gender] where gender is 1 for M, 0 for F/unknown.
    """
    name = os.path.basename(path)
    stem, _ext = os.path.splitext(name)
    parts = stem.split("_")
    if not parts:
        return np.asarray([0.0, 0.0], dtype=np.float32)
    tail = parts[-1]
    try:
        if "-" in tail:
            tail = tail.split("-")[0]
        gender_c = tail[0].upper()
        age = int(tail[1:])
        gender = 1.0 if gender_c == "M" else 0.0
        age_norm = float(age) / 19.0
        return np.asarray([age_norm, gender], dtype=np.float32)
    except Exception:
        return np.asarray([0.0, 0.0], dtype=np.float32)


@dataclass(frozen=True)
class _Sample:
    path: str
    y: int
    meta: np.ndarray


class _FolderDataset(torch.utils.data.Dataset):
    def __init__(self, *, data_root: str, split: str, transform):
        self.data_root = str(data_root)
        self.split = str(split)
        self.transform = transform

        split_dir = Path(self.data_root) / self.split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing split dir: {split_dir}")

        class_dirs = [p for p in sorted(split_dir.iterdir()) if p.is_dir()]
        if not class_dirs:
            raise RuntimeError(f"No class subfolders found under: {split_dir}")

        samples: list[_Sample] = []
        for cls_dir in class_dirs:
            cls_name = cls_dir.name
            try:
                y = int(cls_name)
            except ValueError:
                # fall back to stable sorted index
                y = class_dirs.index(cls_dir)
            for p in sorted(cls_dir.rglob("*")):
                if not p.is_file():
                    continue
                if p.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                    continue
                meta = _parse_meta_from_filename(str(p))
                samples.append(_Sample(path=str(p), y=int(y), meta=meta))

        if not samples:
            raise RuntimeError(f"Found 0 images under: {split_dir}")

        self.samples = samples
        self.num_classes = int(max(s.y for s in samples) + 1)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        from PIL import Image

        s = self.samples[idx]
        img = Image.open(s.path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        y = torch.tensor(int(s.y), dtype=torch.long)
        meta = torch.from_numpy(s.meta.astype(np.float32))
        return img, y, meta, s.path


def _bootstrap_ci(accs: np.ndarray) -> dict[str, float]:
    lo = float(np.percentile(accs, 2.5))
    hi = float(np.percentile(accs, 97.5))
    return {"ci95_low": lo, "ci95_high": hi}


def _accuracy_and_bootstrap(y_true: np.ndarray, y_pred: np.ndarray, *, bootstraps: int, seed: int) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true{y_true.shape} vs y_pred{y_pred.shape}")
    n = int(y_true.shape[0])
    correct = (y_true == y_pred).astype(np.float32)
    acc = float(correct.mean()) if n else 0.0
    rng = np.random.default_rng(int(seed))
    boot = np.empty((int(bootstraps),), dtype=np.float32)
    for i in range(int(bootstraps)):
        idx = rng.integers(0, n, size=n, endpoint=False)
        boot[i] = float(correct[idx].mean()) if n else 0.0
    out: dict[str, Any] = {"n": n, "acc": acc, "bootstraps": int(bootstraps), "seed": int(seed)}
    out.update(_bootstrap_ci(boot))
    return out


def _strip_module_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not state:
        return state
    if not any(k.startswith("module.") for k in state.keys()):
        return state
    return {k[len("module.") :]: v for k, v in state.items()}


def _load_torch_checkpoint(path: str) -> Any:
    return torch.load(path, map_location="cpu")

def _as_logits(out: Any) -> torch.Tensor:
    if isinstance(out, (tuple, list)):
        return out[0]
    if hasattr(out, "logits"):
        return out.logits
    return out


def _infer_backend(weights_path: str, ckpt_obj: Any) -> str:
    if weights_path.lower().endswith(".pt"):
        return "yolo"
    if isinstance(ckpt_obj, dict) and "config" in ckpt_obj:
        cfg = ckpt_obj.get("config")
        # True MetaFG checkpoints store a yacs CfgNode object.
        if hasattr(cfg, "defrost") and hasattr(cfg, "freeze"):
            return "metafg"
    if isinstance(ckpt_obj, dict):
        payload = ckpt_obj.get("payload")
        if isinstance(payload, dict):
            backend = payload.get("backend")
            if backend in {"repo", "metafg"}:
                return "repo"
            if backend == "torchvision":
                return "torchvision"
            if backend == "timm":
                return "timm"
            # Back-compat: some older checkpoints only store the short model name.
            if payload.get("model") == "metaformer":
                return "repo"
            if payload.get("repo_model"):
                return "repo"
        if "variant_cfg" in ckpt_obj and isinstance(ckpt_obj.get("variant_cfg"), dict):
            return "repo"
    return "timm"


def _build_model_from_metafg_checkpoint(ckpt: dict[str, Any], num_classes: int, device: torch.device):
    # Uses this repo's MetaFG/MetaFG_meta model registry.
    from models import build_model as build_metafg_model

    cfg = ckpt.get("config", None)
    if cfg is None:
        raise ValueError("MetaFG backend requires checkpoint['config'].")

    cfg.defrost()
    cfg.MODEL.NUM_CLASSES = int(num_classes)
    cfg.freeze()

    model = build_metafg_model(cfg).to(device)
    state = ckpt.get("model", ckpt)
    if isinstance(state, dict):
        state = _strip_module_prefix(state)
    msg = model.load_state_dict(state, strict=False)
    return model, cfg, str(msg)


def _build_model_from_repo_checkpoint(
    *,
    ckpt_obj: Any,
    num_classes: int,
    img_size: int,
    device: torch.device,
    cfg_path: Optional[str],
    repo_model: Optional[str],
) -> tuple[torch.nn.Module, bool, dict[str, Any]]:
    if not isinstance(ckpt_obj, dict):
        raise ValueError("repo backend expects a dict checkpoint.")

    # Case A: modifications best.pth from train_eval.py (has variant_cfg dict).
    if "variant_cfg" in ckpt_obj and isinstance(ckpt_obj["variant_cfg"], dict):
        from modifications.model_variants import VariantConfig, build_model as build_variant_model

        vc = dict(ckpt_obj["variant_cfg"])
        vc["num_classes"] = int(num_classes)
        vc["img_size"] = int(img_size)
        vcfg = VariantConfig(**vc)
        model = build_variant_model(vcfg).to(device)
        state = ckpt_obj.get("model", ckpt_obj)
        if not isinstance(state, dict):
            raise ValueError("Unsupported state dict format in repo checkpoint.")
        state = _strip_module_prefix(state)
        model.load_state_dict(state, strict=False)
        use_meta = str(vc.get("variant", "")) != "image_only"
        return model, use_meta, {"repo_kind": "variant_cfg", "variant": vc.get("variant"), "model_name": vc.get("model_name")}

    # Case B: modifications baseline best.pth from train_image_only_baseline.py (has payload with cfg path + repo_model).
    payload = ckpt_obj.get("payload", {})
    if isinstance(payload, dict):
        cfg_path = payload.get("cfg") or cfg_path
        repo_model = payload.get("repo_model") or repo_model
        # Back-compat for older "metaformer" baselines that didn't store repo_model/cfg.
        if payload.get("model") == "metaformer":
            cfg_path = cfg_path or os.path.join("configs", "MetaFG_0_224.yaml")
            repo_model = repo_model or "MetaFG_0"

    if not cfg_path or not repo_model:
        raise ValueError("repo backend needs --cfg and --repo-model, or a checkpoint payload containing them.")

    from config import get_config
    import argparse as _argparse
    from models import build_model as build_metafg_model

    yacs_args = _argparse.Namespace(
        cfg=str(cfg_path),
        opts=None,
        batch_size=None,
        data_path="",
        zip=False,
        cache_mode="part",
        resume=None,
        accumulation_steps=None,
        use_checkpoint=False,
        amp_opt_level="O0",
        output="",
        tag="default",
        eval=True,
        throughput=False,
        num_workers=0,
        lr=None,
        weight_decay=None,
        min_lr=None,
        warmup_lr=None,
        epochs=None,
        warmup_epochs=None,
        dataset=None,
        lr_scheduler_name=None,
        pretrain=None,
        tensorboard=False,
        local_rank=0,
    )
    cfg = get_config(yacs_args)
    cfg.defrost()
    cfg.MODEL.NAME = str(repo_model)
    cfg.MODEL.NUM_CLASSES = int(num_classes)
    cfg.DATA.ADD_META = False
    cfg.DATA.IMG_SIZE = int(img_size)
    cfg.freeze()

    model = build_metafg_model(cfg).to(device)
    state = ckpt_obj.get("model", ckpt_obj)
    if not isinstance(state, dict):
        raise ValueError("Unsupported state dict format in repo checkpoint.")
    state = _strip_module_prefix(state)
    model.load_state_dict(state, strict=False)
    return model, False, {"repo_kind": "baseline", "repo_model": str(repo_model), "cfg": str(cfg_path)}


def _build_model_from_timm_checkpoint(
    *,
    ckpt_obj: Any,
    timm_model: Optional[str],
    num_classes: int,
    img_size: int,
    device: torch.device,
):
    if timm_model is None and isinstance(ckpt_obj, dict) and isinstance(ckpt_obj.get("payload"), dict):
        timm_model = ckpt_obj["payload"].get("timm_model") or None
    if timm_model is None and isinstance(ckpt_obj, dict) and isinstance(ckpt_obj.get("payload"), dict):
        # fallback: map from our short `--model` choices
        short = ckpt_obj["payload"].get("model")
        if isinstance(short, str) and short:
            mapping = {
                "swin_t": "swin_tiny_patch4_window7_224",
                "convnext_t": "convnext_tiny",
                "convnextv2_t": "convnextv2_tiny",
                "vit": "vit_base_patch16_224",
                "alexnet": "alexnet",
                "efficientnetv2": "tf_efficientnetv2_s",
                "densenet201": "densenet201",
                "inceptionv3": "inception_v3",
                "vgg16": "vgg16",
                "googlenet": "googlenet",
                "resnet50": "resnet50",
            }
            timm_model = mapping.get(short) or None

    if not timm_model:
        raise ValueError("timm backend requires --timm-model (or a checkpoint containing payload.timm_model).")

    import timm

    create_kwargs = dict(pretrained=False, num_classes=int(num_classes))
    try:
        model = timm.create_model(timm_model, img_size=int(img_size), **create_kwargs)
    except TypeError as e:
        if "img_size" in str(e):
            model = timm.create_model(timm_model, **create_kwargs)
        else:
            raise

    state = ckpt_obj
    if isinstance(ckpt_obj, dict):
        state = ckpt_obj.get("model", ckpt_obj)
    if not isinstance(state, dict):
        raise ValueError("Unsupported checkpoint format for timm backend.")
    state = _strip_module_prefix(state)
    model.load_state_dict(state, strict=False)
    model.to(device)
    return model


@torch.no_grad()
def _predict_pytorch(model: torch.nn.Module, data_loader, device: torch.device, *, use_meta: bool) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys: list[int] = []
    preds: list[int] = []
    for images, targets, meta, _paths in data_loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        meta = meta.to(device, non_blocking=True)

        if use_meta:
            logits = _as_logits(model(images, meta))
        else:
            logits = _as_logits(model(images))
        p = torch.argmax(logits, dim=1)
        ys.extend(targets.cpu().tolist())
        preds.extend(p.cpu().tolist())
    return np.asarray(ys, dtype=np.int64), np.asarray(preds, dtype=np.int64)


def _build_model_from_torchvision_checkpoint(*, ckpt_obj: Any, model_name: Optional[str], num_classes: int, device: torch.device):
    if not isinstance(ckpt_obj, dict):
        raise ValueError("torchvision backend expects a dict checkpoint.")
    payload = ckpt_obj.get("payload", {})
    if model_name is None and isinstance(payload, dict):
        model_name = payload.get("torchvision_model") or payload.get("model")
    if not model_name:
        raise ValueError("torchvision backend requires payload.torchvision_model (or pass a supported payload.model).")

    try:
        from torchvision import models as tvm
    except Exception as e:
        raise RuntimeError(f"Failed to import torchvision: {type(e).__name__}: {e}") from e

    name = str(model_name)
    if name == "alexnet":
        model = tvm.alexnet(num_classes=int(num_classes))
    elif name == "googlenet":
        model = tvm.googlenet(num_classes=int(num_classes), aux_logits=False)
    elif name == "resnet50":
        model = tvm.resnet50(num_classes=int(num_classes))
    elif name == "vgg16":
        model = tvm.vgg16(num_classes=int(num_classes))
    elif name == "densenet201":
        model = tvm.densenet201(num_classes=int(num_classes))
    elif name == "inceptionv3":
        model = tvm.inception_v3(num_classes=int(num_classes), aux_logits=False)
    else:
        raise ValueError(f"Unsupported torchvision model: {name}")

    state = ckpt_obj.get("model", ckpt_obj)
    if not isinstance(state, dict):
        raise ValueError("Unsupported state dict format in torchvision checkpoint.")
    state = _strip_module_prefix(state)
    model.load_state_dict(state, strict=False)
    model.to(device)
    return model


def _predict_yolo(weights_path: str, data_root: str, split: str, img_size: int) -> tuple[np.ndarray, np.ndarray]:
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise RuntimeError(
            "Missing dependency: ultralytics (needed for .pt YOLO weights). "
            "Install it (offline wheel or pip) and rerun.\n"
            f"Original import error: {type(e).__name__}: {e}"
        )

    split_dir = Path(data_root) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing split dir: {split_dir}")

    # Collect ground-truth labels by folder name.
    y_true: list[int] = []
    paths: list[str] = []
    class_dirs = [p for p in sorted(split_dir.iterdir()) if p.is_dir()]
    for cls_dir in class_dirs:
        try:
            y = int(cls_dir.name)
        except ValueError:
            y = class_dirs.index(cls_dir)
        for p in sorted(cls_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                paths.append(str(p))
                y_true.append(int(y))

    if not paths:
        raise RuntimeError(f"Found 0 images under: {split_dir}")

    model = YOLO(weights_path)
    # Run once; bootstrap uses stored predictions.
    results = model.predict(paths, imgsz=int(img_size), verbose=False)
    y_pred: list[int] = []
    for r in results:
        # Classification result: r.probs.top1 is the predicted class index.
        if hasattr(r, "probs") and r.probs is not None:
            y_pred.append(int(r.probs.top1))
        else:
            raise RuntimeError("Unexpected ultralytics result format (missing probs).")

    return np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)


def main() -> int:
    args = _parse_args()
    device = _infer_device(args.device)
    weights_list = _expand_globs(list(args.weights))
    if not weights_list:
        raise SystemExit("No weights matched.")

    results: list[dict[str, Any]] = []

    # Dataset / loader for torch models.
    transform = _build_eval_transform(int(args.img_size))
    ds = _FolderDataset(data_root=args.data_root, split=args.split, transform=transform)
    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=bool(device.type == "cuda"),
        drop_last=False,
    )

    for w in weights_list:
        w_path = str(w)
        if not os.path.exists(w_path):
            raise FileNotFoundError(w_path)

        entry: dict[str, Any] = {"weights": w_path, "backend": args.backend}

        if args.backend == "yolo" or (args.backend == "auto" and w_path.lower().endswith(".pt")):
            y_true, y_pred = _predict_yolo(w_path, args.data_root, args.split, int(args.img_size))
            entry["backend"] = "yolo"
        else:
            ckpt_obj = _load_torch_checkpoint(w_path)
            backend = args.backend if args.backend != "auto" else _infer_backend(w_path, ckpt_obj)
            entry["backend"] = backend

            if backend == "metafg":
                if not isinstance(ckpt_obj, dict):
                    raise ValueError("MetaFG backend expects a dict checkpoint.")
                model, cfg, load_msg = _build_model_from_metafg_checkpoint(ckpt_obj, ds.num_classes, device)
                entry["metafg_model_name"] = getattr(cfg.MODEL, "NAME", None)
                entry["metafg_add_meta"] = bool(getattr(cfg.DATA, "ADD_META", False))
                entry["load_msg"] = str(load_msg)
                y_true, y_pred = _predict_pytorch(model, dl, device, use_meta=bool(getattr(cfg.DATA, "ADD_META", False)))
            elif backend == "repo":
                model, use_meta, meta = _build_model_from_repo_checkpoint(
                    ckpt_obj=ckpt_obj,
                    num_classes=ds.num_classes,
                    img_size=int(args.img_size),
                    device=device,
                    cfg_path=args.cfg,
                    repo_model=args.repo_model,
                )
                entry.update(meta)
                y_true, y_pred = _predict_pytorch(model, dl, device, use_meta=bool(use_meta))
            elif backend == "torchvision":
                model = _build_model_from_torchvision_checkpoint(
                    ckpt_obj=ckpt_obj,
                    model_name=None,
                    num_classes=ds.num_classes,
                    device=device,
                )
                y_true, y_pred = _predict_pytorch(model, dl, device, use_meta=False)
            elif backend == "timm":
                model = _build_model_from_timm_checkpoint(
                    ckpt_obj=ckpt_obj,
                    timm_model=args.timm_model,
                    num_classes=ds.num_classes,
                    img_size=int(args.img_size),
                    device=device,
                )
                y_true, y_pred = _predict_pytorch(model, dl, device, use_meta=False)
            else:
                raise ValueError(f"Unsupported backend: {backend}")

        entry.update(_accuracy_and_bootstrap(y_true, y_pred, bootstraps=int(args.bootstraps), seed=int(args.seed)))
        results.append(entry)
        print(json.dumps(entry), flush=True)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
