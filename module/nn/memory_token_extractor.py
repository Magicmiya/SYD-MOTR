# SYD-MOTR - Look-Again Memory (LAM)
# SPDX-FileCopyrightText: 2026 MiyaLiu
# SPDX-License-Identifier: LicenseRef-MITNC-1.1

"""Look-again memory-token extraction from final decoder states and image features."""

import copy

import torch
import torch.nn as nn

from .common.box_position import box_position_input


class LookAgainMemory(nn.Module):
    """Re-aggregate image features at final decoder references to produce memory tokens."""

    def __init__(
        self,
        hidden_dim: int,
        cross_attn: nn.Module,
        dropout: nn.Module,
        norm: nn.Module,
        position_emb_mode: str = "raw",
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.position_emb_mode = position_emb_mode
        self.cross_attn = copy.deepcopy(cross_attn)
        self.dropout = copy.deepcopy(dropout)
        self.norm = copy.deepcopy(norm)

    def forward(
        self,
        decoder_tokens: torch.Tensor,
        reference_points: torch.Tensor,
        features: torch.Tensor,
        features_spatial_shapes: torch.Tensor,
        valid_ratios: torch.Tensor,
        query_pos_head: nn.Module,
        query_mask: torch.Tensor | None = None,
        feats_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        valid_ratios_4d = torch.cat([valid_ratios, valid_ratios], dim=-1)
        memory_reference_points = reference_points[:, :, None] * valid_ratios_4d[:, None]
        memory_query_pos = query_pos_head(box_position_input(
            self.position_emb_mode, reference_points, memory_reference_points[:, :, 0], self.hidden_dim
        ))
        memory_delta, _ = self.cross_attn(
            query=decoder_tokens + memory_query_pos,
            reference_points=memory_reference_points,
            value=features.detach(),
            value_spatial_shapes=features_spatial_shapes,
            value_mask=feats_padding_mask,
            need_weights=False,
        )
        memory_token = self.norm(decoder_tokens + self.dropout(memory_delta))
        if query_mask is not None:
            memory_token = memory_token.masked_fill(query_mask.unsqueeze(-1), 0.0)
        return memory_token
