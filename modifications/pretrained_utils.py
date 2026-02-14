from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import torch

from utils import relative_bias_interpolate


def _as_checkpoint_path(pretrained) -> Optional[Path]:
    if pretrained is None:
        return None
    if isinstance(pretrained, (str, Path)):
        p = Path(str(pretrained))
        return p
    return None


def load_pretrained_into(config, module, logger, *, drop_first_conv: bool = False, extra_drop_keys: Optional[Iterable[str]] = None) -> bool:
    ckpt_path = _as_checkpoint_path(getattr(config.MODEL, "PRETRAINED", None))
    if ckpt_path is None:
        return False
    if not ckpt_path.exists():
        return False

    logger.info(f"Loading pretrained weights from {ckpt_path}")
    checkpoint = torch.load(str(ckpt_path), map_location="cpu")
    if "model" not in checkpoint:
        if "state_dict_ema" in checkpoint:
            checkpoint = {"model": checkpoint["state_dict_ema"]}
        else:
            checkpoint = {"model": checkpoint}

    state = checkpoint["model"]

    if getattr(config.MODEL, "DORP_HEAD", False):
        for k in ["head.weight", "head.bias", "head.fc.weight", "head.fc.bias"]:
            if k in state:
                del state[k]

    if getattr(config.MODEL, "DORP_META", False):
        for k in list(state.keys()):
            if "meta" in k:
                del state[k]

    if drop_first_conv:
        # MetaFG stem's first conv is stage_0[0].
        for k in ["stage_0.0.weight", "stage_0.0.bias"]:
            if k in state:
                del state[k]

    if extra_drop_keys:
        for k in extra_drop_keys:
            if k in state:
                del state[k]

    checkpoint = {"model": state}
    checkpoint = relative_bias_interpolate(checkpoint, config)
    state = checkpoint["model"]

    if "point_coord" in state:
        del state["point_coord"]

    module.load_state_dict(state, strict=False)
    del checkpoint
    torch.cuda.empty_cache()
    return True

