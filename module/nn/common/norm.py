# SYD-MOTR - Channel normalization
# SPDX-FileCopyrightText: 2026 MiyaLiu
# SPDX-License-Identifier: LicenseRef-MITNC-1.1

"""Configurable channel normalization with explicit tensor layout."""

import torch.nn as nn
from .freeze_BN import FrozenBatchNorm2d


class ChannelLayerNorm(nn.LayerNorm):
    """Apply LayerNorm over channels of an NCHW feature map."""

    def forward(self, value):
        return super().forward(value.movedim(1, -1)).movedim(-1, 1)


def build_norm(norm_type, channels, *, layout="NCHW", num_groups=32, eps=1e-5):
    """Build feature-map or token normalization without changing the channel axis."""
    kind = str(norm_type).lower().replace("_", "")
    if layout not in {"NCHW", "BNC"}:
        raise ValueError(f"Unsupported norm layout: {layout}")
    if kind == "ln":
        return (ChannelLayerNorm if layout == "NCHW" else nn.LayerNorm)(channels, eps=eps)
    if layout != "NCHW":
        raise ValueError(f"{norm_type} requires NCHW; use LN for BNC tokens")
    if kind == "bn":
        return nn.BatchNorm2d(channels, eps=eps)
    if kind in {"freezebn", "frozenbn"}:
        return FrozenBatchNorm2d(channels, eps=eps)
    if kind == "gn":
        if num_groups < 1 or channels % num_groups:
            raise ValueError(f"channels={channels} must be divisible by GN groups={num_groups}")
        return nn.GroupNorm(num_groups, channels, eps=eps)
    raise ValueError(f"Unsupported norm type: {norm_type}")
