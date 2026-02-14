from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class _StepScheduler:
    optimizer: object
    base_lrs: list[float]
    decay_steps: int
    decay_rate: float
    warmup_steps: int
    warmup_lr_init: float

    def step_update(self, num_updates: int) -> None:
        if self.warmup_steps > 0 and num_updates < self.warmup_steps:
            t = num_updates / float(self.warmup_steps)
            lrs = [self.warmup_lr_init + (b - self.warmup_lr_init) * t for b in self.base_lrs]
        else:
            # Floor to integer number of decays.
            k = 0 if self.decay_steps <= 0 else (max(num_updates - self.warmup_steps, 0) // self.decay_steps)
            lrs = [b * (self.decay_rate**k) for b in self.base_lrs]
        for pg, lr in zip(self.optimizer.param_groups, lrs):
            pg["lr"] = float(lr)


@dataclass
class _LinearScheduler:
    optimizer: object
    base_lrs: list[float]
    total_steps: int
    lr_min: float
    warmup_steps: int
    warmup_lr_init: float

    def step_update(self, num_updates: int) -> None:
        if self.warmup_steps > 0 and num_updates < self.warmup_steps:
            t = num_updates / float(self.warmup_steps)
            lrs = [self.warmup_lr_init + (b - self.warmup_lr_init) * t for b in self.base_lrs]
        else:
            t = min(max(num_updates - self.warmup_steps, 0), max(self.total_steps - self.warmup_steps, 1))
            denom = max(self.total_steps - self.warmup_steps, 1)
            frac = t / float(denom)
            lrs = [b - (b - self.lr_min) * frac for b in self.base_lrs]
        for pg, lr in zip(self.optimizer.param_groups, lrs):
            pg["lr"] = float(lr)


@dataclass
class _CosineScheduler:
    optimizer: object
    base_lrs: list[float]
    total_steps: int
    lr_min: float
    warmup_steps: int
    warmup_lr_init: float

    def step_update(self, num_updates: int) -> None:
        if self.warmup_steps > 0 and num_updates < self.warmup_steps:
            t = num_updates / float(self.warmup_steps)
            lrs = [self.warmup_lr_init + (b - self.warmup_lr_init) * t for b in self.base_lrs]
        else:
            t = min(max(num_updates - self.warmup_steps, 0), max(self.total_steps - self.warmup_steps, 1))
            denom = max(self.total_steps - self.warmup_steps, 1)
            cos = 0.5 * (1.0 + math.cos(math.pi * (t / float(denom))))
            lrs = [self.lr_min + (b - self.lr_min) * cos for b in self.base_lrs]
        for pg, lr in zip(self.optimizer.param_groups, lrs):
            pg["lr"] = float(lr)


def build_scheduler_compat(config, optimizer, n_iter_per_epoch: int):
    """
    Minimal per-update scheduler compatible with this repo's training loop:
      - returns an object with .step_update(num_updates)

    This avoids relying on timm.scheduler APIs, which changed across timm versions.
    """
    total_steps = int(config.TRAIN.EPOCHS * n_iter_per_epoch)
    warmup_steps = int(config.TRAIN.WARMUP_EPOCHS * n_iter_per_epoch)
    decay_steps = int(config.TRAIN.LR_SCHEDULER.DECAY_EPOCHS * n_iter_per_epoch)

    base_lrs = [float(pg["lr"]) for pg in optimizer.param_groups]
    name = str(config.TRAIN.LR_SCHEDULER.NAME).lower()

    if name == "cosine":
        return _CosineScheduler(
            optimizer=optimizer,
            base_lrs=base_lrs,
            total_steps=total_steps,
            lr_min=float(config.TRAIN.MIN_LR),
            warmup_steps=warmup_steps,
            warmup_lr_init=float(config.TRAIN.WARMUP_LR),
        )
    if name == "linear":
        return _LinearScheduler(
            optimizer=optimizer,
            base_lrs=base_lrs,
            total_steps=total_steps,
            lr_min=float(config.TRAIN.MIN_LR),
            warmup_steps=warmup_steps,
            warmup_lr_init=float(config.TRAIN.WARMUP_LR),
        )
    if name == "step":
        return _StepScheduler(
            optimizer=optimizer,
            base_lrs=base_lrs,
            decay_steps=decay_steps,
            decay_rate=float(config.TRAIN.LR_SCHEDULER.DECAY_RATE),
            warmup_steps=warmup_steps,
            warmup_lr_init=float(config.TRAIN.WARMUP_LR),
        )

    raise ValueError(f"Unsupported scheduler name: {config.TRAIN.LR_SCHEDULER.NAME}")

