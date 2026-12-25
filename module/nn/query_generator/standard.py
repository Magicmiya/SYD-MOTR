# SYD-MOTR - Track query generation for UQG
# SPDX-FileCopyrightText: 2026 MiyaLiu
# SPDX-License-Identifier: LicenseRef-MITNC-1.1

from __future__ import annotations

import torch
import torch.nn as nn

from ..common import FFN, SpatioTemporalEmbedding, inverse_sigmoid
from ..common.transformer import CrossAttention, MultiheadSelfAttention
from ..instance import TrackInstances, TrackState


def newest_first_slots(track: TrackInstances) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return FIFO ages, physical slots, and validity in newest-first order."""
    age = torch.arange(track.memory_len, dtype=torch.long, device=track.device)
    slots = (track.memory_write_ptr[:, None] - 1 - age[None, :]) % track.memory_len
    valid_count = track.memory_valid_cnt.clamp(max=track.memory_len)
    valid_mask = age[None, :] < valid_count[:, None]
    return age, slots, valid_mask


class TrackQueryBuilderBlock(nn.Module):
    """Read track memories, exchange instance context, and refine track queries."""

    def __init__(
        self,
        hidden_dim: int,
        memory_nhead: int,
        memory_ffn_dim: int,
        memory_dropout: float,
        memory_activation: str,
        use_temporal_attention: bool = True,
        use_spatial_attention: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(use_temporal_attention, bool) or not isinstance(use_spatial_attention, bool):
            raise TypeError("TQG attention switches must be bool")
        self.use_temporal_attention = use_temporal_attention
        self.use_spatial_attention = use_spatial_attention
        self.memory_cross_attn = CrossAttention(
            embedding_dim=hidden_dim,
            num_heads=memory_nhead,
            dropout=memory_dropout,
        )
        self.memory_norm = nn.LayerNorm(hidden_dim)
        self.track_self_attn = MultiheadSelfAttention(
            hidden_dim,
            memory_nhead,
            dropout=memory_dropout,
        )
        self.track_norm = nn.LayerNorm(hidden_dim)
        self.ffn = FFN(
            d_model=hidden_dim,
            dim_feedforward=memory_ffn_dim,
            activation=memory_activation,
            dropout=memory_dropout,
        )

    def forward(
        self,
        track_query: torch.Tensor,
        memory: torch.Tensor,
        memory_temporal_pos: torch.Tensor,
        memory_padding_mask: torch.Tensor,
        track_query_temporal_pos: torch.Tensor,
        track_spatial_pos: torch.Tensor,
        track_attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_temporal_attention:
            memory_context = self.memory_cross_attn(
                q=track_query + track_query_temporal_pos,
                k=memory + memory_temporal_pos,
                v=memory,
                key_padding_mask=memory_padding_mask,
            )
            track_query = self.memory_norm(track_query + memory_context)

        track_tokens = track_query.transpose(0, 1)
        if self.use_spatial_attention:
            track_context, _ = self.track_self_attn(
                x=track_tokens,
                pos=track_spatial_pos[None, :, :],
                attn_mask=track_attn_mask,
                need_weights=False,
            )
            track_tokens = self.track_norm(track_tokens + track_context)
        track_tokens = self.ffn(track_tokens)
        return track_tokens.transpose(0, 1)


class LongTermMemoryCompressor(nn.Module):
    """Keep the checkpoint parameters for the compressor, which is inactive in FIFO inference."""

    def __init__(
        self,
        hidden_dim: int,
        memory_nhead: int,
        memory_ffn_dim: int,
        memory_dropout: float,
        memory_activation: str,
    ) -> None:
        super().__init__()
        self.raw_cross_attn = CrossAttention(
            embedding_dim=hidden_dim,
            num_heads=memory_nhead,
            dropout=memory_dropout,
        )
        self.raw_norm = nn.LayerNorm(hidden_dim)
        self.reference_cross_attn = CrossAttention(
            embedding_dim=hidden_dim,
            num_heads=memory_nhead,
            dropout=memory_dropout,
        )
        self.reference_norm = nn.LayerNorm(hidden_dim)
        self.ffn = FFN(
            d_model=hidden_dim,
            dim_feedforward=memory_ffn_dim,
            activation=memory_activation,
            dropout=memory_dropout,
        )


class TrackQueryBuilder(nn.Module):
    """Construct one transient decoder query from every track's raw MemoryBank."""

    def __init__(
        self,
        hidden_dim: int,
        memory_capacity: int,
        num_blocks: int,
        num_longterm_memory: int,
        memory_nhead: int,
        memory_ffn_dim: int,
        memory_dropout: float,
        memory_activation: str,
        use_temporal_attention: bool = True,
        use_spatial_attention: bool = True,
        temporal_embedding_type: str = "learned",
    ) -> None:
        super().__init__()
        if not isinstance(num_blocks, int) or isinstance(num_blocks, bool) or num_blocks < 1:
            raise ValueError(f"num_blocks must be a positive integer, got {num_blocks!r}")
        if not isinstance(num_longterm_memory, int) or isinstance(num_longterm_memory, bool) or num_longterm_memory < 1:
            raise ValueError(f"num_longterm_memory must be a positive integer, got {num_longterm_memory!r}")
        if hidden_dim % memory_nhead != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by memory_nhead={memory_nhead}")

        self.hidden_dim = hidden_dim
        self.num_longterm_memory = num_longterm_memory
        self.spatiotemporal_embedding = SpatioTemporalEmbedding(
            hidden_dim=hidden_dim,
            num_temporal_bins=memory_capacity,
            temporal_embedding_type=temporal_embedding_type,
        )
        self.track_query_temporal_embed = nn.Parameter(torch.empty(1, 1, hidden_dim))
        self.longterm_memory = nn.Parameter(torch.empty(num_longterm_memory, hidden_dim))
        self.longterm_memory_temporal_embed = nn.Parameter(torch.empty(1, 1, hidden_dim))
        self.lost_position_embed = nn.Parameter(torch.empty(1, hidden_dim))
        self.blocks = nn.ModuleList(
            [
                TrackQueryBuilderBlock(
                    hidden_dim=hidden_dim,
                    memory_nhead=memory_nhead,
                    memory_ffn_dim=memory_ffn_dim,
                    memory_dropout=memory_dropout,
                    memory_activation=memory_activation,
                    use_temporal_attention=use_temporal_attention,
                    use_spatial_attention=use_spatial_attention,
                )
                for _ in range(num_blocks)
            ]
        )
        self.memory_compressor = LongTermMemoryCompressor(
            hidden_dim=hidden_dim,
            memory_nhead=memory_nhead,
            memory_ffn_dim=memory_ffn_dim,
            memory_dropout=memory_dropout,
            memory_activation=memory_activation,
        )

        init_bound = (3.0**0.5) * 0.02
        nn.init.uniform_(self.track_query_temporal_embed, -init_bound, init_bound)
        nn.init.uniform_(self.longterm_memory, -init_bound, init_bound)
        nn.init.uniform_(self.longterm_memory_temporal_embed, -init_bound, init_bound)
        nn.init.uniform_(self.lost_position_embed, -init_bound, init_bound)

    def forward(
        self,
        tracks: list[TrackInstances],
        device: torch.device,
    ):
        """Pack track queries as a prefix, preserving TrackInstances order."""
        batch_size = len(tracks)
        max_tracks = max((len(track) for track in tracks), default=0)
        anchors = torch.zeros((batch_size, max_tracks, 4), dtype=torch.float32, device=device)
        contents = torch.zeros((batch_size, max_tracks, self.hidden_dim), dtype=torch.float32, device=device)
        pad_mask = torch.ones((batch_size, max_tracks), dtype=torch.bool, device=device)
        fake_mask = torch.zeros((batch_size, max_tracks), dtype=torch.bool, device=device)

        for batch_idx, track in enumerate(tracks):
            num_tracks = len(track)
            if num_tracks == 0:
                continue
            if track.longterm_memory_len != self.num_longterm_memory:
                raise ValueError(
                    "Track long-term memory length does not match QueryConstructor: "
                    f"{track.longterm_memory_len} != {self.num_longterm_memory}"
                )

            age, slots, valid_mask = newest_first_slots(track)
            longterm_values = track.longterm_memory_tokens.detach()
            longterm_record_ids = track.longterm_memory_record_ids.detach()

            shortterm_memory = track.memory_tokens.gather(
                1,
                slots[:, :, None].expand(-1, -1, track.hidden_dim),
            )
            shortterm_memory = shortterm_memory.detach()
            memory_boxes = track.memory_boxes.gather(
                1,
                slots[:, :, None].expand(-1, -1, 4),
            )

            dtype = shortterm_memory.dtype
            slot_age = age[None, :].expand(num_tracks, -1)
            shortterm_temporal_pos = self.spatiotemporal_embedding.encode_temporal(slot_age).to(dtype=dtype)
            shortterm_temporal_pos = shortterm_temporal_pos * valid_mask[:, :, None].to(dtype=dtype)

            instance_longterm_valid = (longterm_record_ids >= 0).all(dim=1)
            global_longterm = self.longterm_memory.to(device=track.device, dtype=dtype)
            longterm_memory = torch.where(
                instance_longterm_valid[:, None, None],
                longterm_values,
                global_longterm[None].expand(num_tracks, -1, -1),
            )
            longterm_temporal_pos = self.longterm_memory_temporal_embed.to(dtype=dtype).expand(
                num_tracks,
                self.num_longterm_memory,
                -1,
            )
            memory = torch.cat((shortterm_memory, longterm_memory), dim=1)
            memory_temporal_pos = torch.cat((shortterm_temporal_pos, longterm_temporal_pos), dim=1)
            memory_padding_mask = torch.cat(
                (
                    ~valid_mask,
                    torch.zeros(
                        (num_tracks, self.num_longterm_memory),
                        dtype=torch.bool,
                        device=track.device,
                    ),
                ),
                dim=1,
            )

            has_memory = valid_mask.any(dim=1)
            latest_reliable_box = torch.where(
                has_memory[:, None],
                memory_boxes[:, 0],
                track.boxes.detach(),
            ).clamp(0.0, 1.0)
            box_pos = self.spatiotemporal_embedding.encode_spatial(latest_reliable_box.detach()).to(dtype=dtype)
            unreliable_position = (
                (track.states == int(TrackState.CONFUSED))
                | (track.states == int(TrackState.LOST))
                | (track.states == int(TrackState.FAKE))
                | (~has_memory)
            )
            track_spatial_pos = torch.where(
                unreliable_position[:, None],
                self.lost_position_embed.to(dtype=dtype).expand(num_tracks, -1),
                box_pos,
            )

            # The newest reliable observation is the identity-preserving content anchor.
            latest_memory = shortterm_memory[:, :1, :]
            track_query = torch.where(
                has_memory[:, None, None],
                latest_memory,
                torch.zeros_like(latest_memory),
            )
            track_query_temporal_pos = self.track_query_temporal_embed.to(dtype=dtype).expand(
                num_tracks,
                -1,
                -1,
            )
            stable_state = (track.states == int(TrackState.NEW)) | (track.states == int(TrackState.RELIABLE))
            can_read_stable = (track.states != int(TrackState.FAKE)) & (track.states != int(TrackState.DEAD))
            allow_track_attention = can_read_stable[:, None] & stable_state[None, :]
            allow_track_attention |= torch.eye(num_tracks, dtype=torch.bool, device=track.device)
            # Unreliable tracks can read stable tracks, but cannot affect them or each other.
            track_attn_mask = ~allow_track_attention
            for block in self.blocks:
                track_query = block(
                    track_query=track_query,
                    memory=memory,
                    memory_temporal_pos=memory_temporal_pos,
                    memory_padding_mask=memory_padding_mask,
                    track_query_temporal_pos=track_query_temporal_pos,
                    track_spatial_pos=track_spatial_pos,
                    track_attn_mask=track_attn_mask,
                )

            anchors[batch_idx, :num_tracks] = inverse_sigmoid(latest_reliable_box).to(device=device)
            contents[batch_idx, :num_tracks] = track_query[:, 0, :].to(device=device, dtype=torch.float32)
            pad_mask[batch_idx, :num_tracks] = False
            fake_mask[batch_idx, :num_tracks] = track.states == int(TrackState.FAKE)

        return anchors.detach(), contents, pad_mask, fake_mask
