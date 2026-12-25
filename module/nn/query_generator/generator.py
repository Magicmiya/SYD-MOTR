# SYD-MOTR - Unified Temporal-based Query Generator (UQG)
# SPDX-FileCopyrightText: 2026 MiyaLiu
# SPDX-License-Identifier: LicenseRef-MITNC-1.1

"""Compose independent tracking and detection query generators."""

import torch
import torch.nn as nn
from ..instance import TrackInstances
from .standard import TrackQueryBuilder
from .hybrid import HybridQueryGenerator
from .history import build_track_history


class UnifiedTemporalBasedQueryGenerator(nn.Module):
    def __init__(self, tracking_query_generator, detection_query_generator, hidden_dim, decoder_nhead, track_mode):
        super().__init__()
        self.tracking_query_generator = tracking_query_generator
        self.detection_query_generator = detection_query_generator
        self.hidden_dim = hidden_dim
        self.decoder_nhead = decoder_nhead
        self.track_mode = track_mode
        self.inference_history_limit = None

    @property
    def st_embedding(self):
        return getattr(self.detection_query_generator, "st_embedding", None)

    def _mask_fake_queries(
        self,
        attn_mask: torch.Tensor | None,
        query_mask: torch.Tensor,
        fake_track_mask: torch.Tensor,
        track_start: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Mask transient rows before the decoder reads track queries."""
        full_fake_mask = torch.zeros_like(query_mask)
        full_fake_mask[:, track_start : track_start + fake_track_mask.shape[1]] = fake_track_mask
        output_mask = query_mask | full_fake_mask
        if attn_mask is None or not bool(full_fake_mask.any()):
            return attn_mask, output_mask, full_fake_mask

        batch_size, query_num = query_mask.shape
        one_way_block = (~full_fake_mask)[:, :, None] & full_fake_mask[:, None, :]
        if attn_mask.ndim == 2:
            batch_mask = attn_mask[None].expand(batch_size, -1, -1) | one_way_block
            attn_mask = (
                batch_mask[:, None]
                .expand(-1, self.decoder_nhead, -1, -1)
                .reshape(batch_size * self.decoder_nhead, query_num, query_num)
            )
        elif attn_mask.ndim == 3 and attn_mask.shape[0] == batch_size * self.decoder_nhead:
            head_mask = attn_mask.reshape(batch_size, self.decoder_nhead, query_num, query_num)
            attn_mask = (head_mask | one_way_block[:, None]).reshape(
                batch_size * self.decoder_nhead,
                query_num,
                query_num,
            )
        else:
            raise ValueError(f"Unsupported decoder attention mask shape {tuple(attn_mask.shape)}")
        return attn_mask, output_mask, full_fake_mask

    def forward(self, *, trackers: list[TrackInstances], features: torch.Tensor, **kwargs):
        anchors, contents, pad_mask, fake_mask = self.tracking_query_generator(trackers, device=features.device)
        kwargs["history_context"] = build_track_history(
            trackers,
            self.hidden_dim,
            features.device,
            mode=self.track_mode,
            max_state=self.detection_query_generator.qpn_interact_max_state,
            max_age=self.inference_history_limit,
        )
        outputs = self.detection_query_generator(
            trackers=trackers, features=features, track_queries=(anchors.detach(), contents, pad_mask), **kwargs
        )
        query_contents, query_anchors, attn_mask, query_mask, meta = outputs
        meta.setdefault("decoder_query_mask", query_mask)
        attn_mask, query_mask, full_fake_mask = self._mask_fake_queries(
            attn_mask=attn_mask,
            query_mask=query_mask,
            fake_track_mask=fake_mask,
            track_start=int(meta["split"][1]),
        )
        meta["fake_query_mask"] = full_fake_mask
        meta["tracks"] = trackers
        return query_contents, query_anchors, attn_mask, query_mask, meta


def build(config):
    hidden = config["Decoder"]["hidden_dim"]
    heads = config["Decoder"]["nhead"]
    capacity = config["memory_capacity"]
    tracking = TrackQueryBuilder(
        hidden_dim=hidden, memory_capacity=capacity, num_blocks=3, num_longterm_memory=4,
        memory_nhead=heads, memory_ffn_dim=2048, memory_dropout=0.0, memory_activation="gelu",
    )
    detection = HybridQueryGenerator(
        hidden_dim=hidden, num_heads=heads, num_classes=1, num_queries=200, num_blocks=3,
        num_temporal_bins=capacity, num_learnable_memory=32, init_feat_levels=[-1],
        qpn_interact_max_state=1,
    )
    return UnifiedTemporalBasedQueryGenerator(tracking, detection, hidden, heads, "standard")
