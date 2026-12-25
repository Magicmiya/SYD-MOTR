# SYD-MOTR - Image feature extraction
# SPDX-FileCopyrightText: 2026 MiyaLiu
# SPDX-License-Identifier: LicenseRef-MITNC-1.1

"""Reusable image features, including the final projection consumed by queries and decoder."""

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .nn.common import NestedTensor, build_norm


class FeatureExtractor(nn.Module):
    def __init__(
        self, backbone, encoder, feat_channels, hidden_dim=256, feat_levels=3, norm_style="GN", norm_groups=32,
        imagenet_normalize=False,
    ):
        super().__init__()
        if not 0 < len(feat_channels) <= feat_levels:
            raise ValueError("Feature levels must cover all encoder outputs")
        self.backbone = backbone
        self.encoder = encoder
        self.imagenet_normalize = imagenet_normalize
        if imagenet_normalize:
            self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.output_proj = nn.ModuleList()
        if hasattr(encoder, "output_channels"):
            if encoder.output_channels != (hidden_dim,) * feat_levels:
                raise ValueError("Projected encoder outputs must match Decoder.feat_levels and hidden_dim")
            self.output_proj.extend(nn.Identity() for _ in encoder.output_channels)
            return
        for level in range(feat_levels):
            extra = level >= len(feat_channels)
            in_channels = (
                (feat_channels[-1] if level == len(feat_channels) else hidden_dim) if extra else feat_channels[level]
            )
            self.output_proj.append(
                nn.Sequential(
                    OrderedDict(
                        [
                            (
                                "conv",
                                nn.Conv2d(
                                    in_channels,
                                    hidden_dim,
                                    3 if extra else 1,
                                    stride=2 if extra else 1,
                                    padding=1 if extra else 0,
                                    bias=False,
                                ),
                            ),
                            ("norm", build_norm(norm_style, hidden_dim, num_groups=norm_groups)),
                        ]
                    )
                )
            )
            nn.init.xavier_uniform_(self.output_proj[-1].conv.weight)

    def _forward_tensors(self, tensors, masks):
        if self.imagenet_normalize:
            tensors = (tensors - self.rgb_mean) / self.rgb_std
            if masks is not None:
                # Match normalization before zero-padding in the reference input pipeline.
                tensors = tensors.masked_fill(masks[:, None], 0)
        features, feature_masks = self.encoder(self.backbone(NestedTensor(tensors, masks)), masks)
        projected = [self.output_proj[i](value) for i, value in enumerate(features)]
        feature_masks = list(feature_masks)
        for level in range(len(features), len(self.output_proj)):
            source = features[-1] if level == len(features) else projected[-1]
            projected.append(self.output_proj[level](source))
            feature_masks.append(
                F.interpolate(feature_masks[-1][:, None].float(), size=projected[-1].shape[-2:], mode="nearest")[
                    :, 0
                ].bool()
            )
        return projected, feature_masks


    def forward(self, frames):
        return self._forward_tensors(frames.tensors, frames.masks)
