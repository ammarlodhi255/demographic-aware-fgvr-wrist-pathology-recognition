from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
from timm.models import create_model

# Ensure the repo's @timm.register_model() definitions are imported.
# Importing `models.build` pulls in MetaFG / MetaFG_meta modules.
import models.build  # noqa: F401


FusionMode = Literal["add", "concat"]
Variant = Literal["token_fusion", "late_fusion", "early_fusion", "image_only"]

def _create_model_compat(name: str, **kwargs):
    try:
        return create_model(name, **kwargs)
    except TypeError as e:
        # Some timm models (e.g., ConvNeXt/ConvNeXtV2) don't accept img_size in their constructor.
        if "img_size" in str(e) and "img_size" in kwargs:
            kw = dict(kwargs)
            kw.pop("img_size", None)
            return create_model(name, **kw)
        raise


@dataclass(frozen=True)
class VariantConfig:
    variant: Variant
    model_name: str
    num_classes: int
    img_size: int
    meta_dims: list[int]
    extra_token_num: int
    meta_mask_prob: float
    meta_mask_type: str
    fusion_mode: FusionMode = "concat"
    early_fusion_channels: int = 8


class LateFusionMetaFG(nn.Module):
    def __init__(
        self,
        *,
        backbone_name: str,
        num_classes: int,
        img_size: int,
        meta_dim: int,
        fusion_mode: FusionMode,
        meta_mask_prob: float,
    ) -> None:
        super().__init__()
        self.fusion_mode = fusion_mode
        self.meta_mask_prob = float(meta_mask_prob)

        # Build a MetaFG image-only backbone and reuse its feature extractor.
        self.backbone = _create_model_compat(
            backbone_name,
            pretrained=False,
            num_classes=num_classes,
            img_size=img_size,
        )

        if not hasattr(self.backbone, "forward_features"):
            raise AttributeError(f"Backbone {backbone_name} missing forward_features()")

        # Infer feature dimension from classifier head.
        if not hasattr(self.backbone, "head") or not isinstance(self.backbone.head, nn.Linear):
            raise AttributeError("Expected backbone.head to be nn.Linear for feature dim inference.")
        feat_dim = int(self.backbone.head.in_features)

        # Replace backbone classifier; we'll classify ourselves.
        self.backbone.head = nn.Identity()

        self.meta_encoder = nn.Sequential(
            nn.Linear(meta_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(feat_dim),
        )

        if self.fusion_mode == "add":
            self.classifier = nn.Linear(feat_dim, num_classes)
        elif self.fusion_mode == "concat":
            self.classifier = nn.Sequential(
                nn.Linear(feat_dim * 2, feat_dim),
                nn.ReLU(inplace=True),
                nn.Linear(feat_dim, num_classes),
            )
        else:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

    def forward(self, x: torch.Tensor, meta: Optional[torch.Tensor] = None) -> torch.Tensor:
        feats = self.backbone.forward_features(x)
        if meta is None:
            raise ValueError("LateFusionMetaFG requires meta tensor.")

        if self.training and self.meta_mask_prob > 0:
            keep = torch.rand((meta.shape[0], 1), device=meta.device) >= self.meta_mask_prob
            meta = meta * keep.to(dtype=meta.dtype)

        meta_emb = self.meta_encoder(meta)
        if self.fusion_mode == "add":
            fused = feats + meta_emb
        else:
            fused = torch.cat([feats, meta_emb], dim=1)
        return self.classifier(fused)


class EarlyFusionMetaFG(nn.Module):
    def __init__(
        self,
        *,
        backbone_name: str,
        num_classes: int,
        img_size: int,
        meta_dim: int,
        early_fusion_channels: int,
        meta_mask_prob: float,
    ) -> None:
        super().__init__()
        self.meta_mask_prob = float(meta_mask_prob)
        self.early_fusion_channels = int(early_fusion_channels)
        if self.early_fusion_channels <= 0:
            raise ValueError("early_fusion_channels must be > 0")

        self.meta_to_channels = nn.Sequential(
            nn.Linear(meta_dim, self.early_fusion_channels),
            nn.ReLU(inplace=True),
        )

        self.backbone = _create_model_compat(
            backbone_name,
            pretrained=False,
            num_classes=num_classes,
            img_size=img_size,
            in_chans=3 + self.early_fusion_channels,
        )

    def forward(self, x: torch.Tensor, meta: Optional[torch.Tensor] = None) -> torch.Tensor:
        if meta is None:
            raise ValueError("EarlyFusionMetaFG requires meta tensor.")

        if self.training and self.meta_mask_prob > 0:
            keep = torch.rand((meta.shape[0], 1), device=meta.device) >= self.meta_mask_prob
            meta = meta * keep.to(dtype=meta.dtype)

        meta_c = self.meta_to_channels(meta).to(dtype=x.dtype)  # (B, Cmeta)
        meta_c = meta_c[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        x_fused = torch.cat([x, meta_c], dim=1)
        return self.backbone(x_fused)


def build_model(cfg: VariantConfig) -> nn.Module:
    if cfg.variant == "image_only":
        return _create_model_compat(cfg.model_name, pretrained=False, num_classes=cfg.num_classes, img_size=cfg.img_size)

    if cfg.variant == "token_fusion":
        # MetaFG_Meta defaults to add_meta=True; we pass add_meta explicitly for clarity.
        return _create_model_compat(
            cfg.model_name,
            pretrained=False,
            num_classes=cfg.num_classes,
            img_size=cfg.img_size,
            add_meta=True,
            meta_dims=cfg.meta_dims,
            extra_token_num=cfg.extra_token_num,
            mask_prob=cfg.meta_mask_prob,
            mask_type=cfg.meta_mask_type,
        )

    if cfg.variant == "late_fusion":
        return LateFusionMetaFG(
            backbone_name=cfg.model_name,
            num_classes=cfg.num_classes,
            img_size=cfg.img_size,
            meta_dim=int(sum(cfg.meta_dims)),
            fusion_mode=cfg.fusion_mode,
            meta_mask_prob=cfg.meta_mask_prob,
        )

    if cfg.variant == "early_fusion":
        return EarlyFusionMetaFG(
            backbone_name=cfg.model_name,
            num_classes=cfg.num_classes,
            img_size=cfg.img_size,
            meta_dim=int(sum(cfg.meta_dims)),
            early_fusion_channels=cfg.early_fusion_channels,
            meta_mask_prob=cfg.meta_mask_prob,
        )

    raise ValueError(f"Unknown variant: {cfg.variant}")
