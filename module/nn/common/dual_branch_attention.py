# SYD-MOTR - Role-Decoupled Self-Attention (RDSA)
# SPDX-FileCopyrightText: 2026 MiyaLiu
# SPDX-License-Identifier: LicenseRef-MITNC-1.1

"""Role-Decoupled Self-Attention over detection and tracking queries."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .transformer import MultiheadSelfAttention


@dataclass(frozen=True)
class BranchMask:
    attention: Tensor
    invalid_queries: Tensor


@dataclass(frozen=True)
class DualBranchAttentionContext:
    track_start: int
    key_start: int
    key_end: int
    first: BranchMask
    second: BranchMask


class RoleDecoupledSelfAttention(MultiheadSelfAttention):
    """Tracking query read with residual/norm, followed by the layer's masked SA.

    Modes 2/3 first read T <- D, then route SA as D <- D,T and T <- T.
    Mode 2 shares the projections; modes 3/4/5 have independent read projections.
    Mode 4 reads T <- D,T and uses unrestricted SA. Mode 1 skips the read.
    Mode 5 keeps the mode 3 read and restricts SA to D <- D and T <- T.
    The layer invokes track_read before SA and retains its original SA residual/norm.
    """

    def __init__(self, embedding_dim: int, num_heads: int, dropout: float = 0.0, mode: int = 1):
        if type(mode) is not int or mode not in (1, 2, 3, 4, 5):
            raise ValueError(f"Decoder.self_attn_mode must be one of 1, 2, 3, 4, 5, got {mode!r}")
        super().__init__(embedding_dim, num_heads, dropout)
        self.mode = mode
        self.track_attn = None
        if mode in (3, 4, 5):
            with torch.random.fork_rng(devices=[]):
                branch = MultiheadSelfAttention(embedding_dim, num_heads, dropout)
            branch.load_state_dict(self.state_dict())
            self.track_attn = branch
        self.track_read = self._passthrough if mode == 1 else self._track_read
        if mode != 1:
            owner = self if mode == 2 else self.track_attn
            self._track_attention = nn.MultiheadAttention.forward.__get__(owner)
            self.track_dropout = nn.Dropout(dropout)
            self.track_norm = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        x: Tensor,
        pos: Tensor | None = None,
        attn_mask: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
        need_weights: bool = True,
        sa_context: DualBranchAttentionContext | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        delta, weights = super().forward(x, pos, attn_mask, key_padding_mask, need_weights)
        if sa_context is not None:
            invalid = sa_context.first.invalid_queries[..., None]
            delta = delta.masked_fill(invalid, 0.0)
            if need_weights:
                weights = weights.masked_fill(invalid, 0.0)
        return delta, weights

    @staticmethod
    def _passthrough(x, pos, sa_context, need_weights=False):
        return x, None

    def _track_read(self, x, pos, sa_context, need_weights=False):
        if sa_context is None or sa_context.key_start == sa_context.key_end:
            return x, None
        start, key_start, key_end = sa_context.track_start, sa_context.key_start, sa_context.key_end
        tracks, values = x[:, start:], x[:, key_start:key_end]
        query = tracks if pos is None else tracks + pos[:, start:]
        key = values if pos is None else values + pos[:, key_start:key_end]
        delta, weights = self._track_attention(
            query, key, values, attn_mask=sa_context.second.attention, need_weights=need_weights
        )
        invalid = sa_context.second.invalid_queries[..., None]
        delta = delta.masked_fill(invalid, 0.0)
        updated = self.track_norm(tracks + self.track_dropout(delta))
        updated = torch.where(invalid, tracks, updated)
        if need_weights:
            weights = weights.masked_fill(invalid, 0.0)
        return torch.cat((x[:, :start], updated), dim=1), weights


# Historical import name used by experiment snapshots.
DualBranchQueryAttention = RoleDecoupledSelfAttention
