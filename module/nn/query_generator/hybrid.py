# SYD-MOTR - UQG detection branch
# Adapted from TAQ-MOTR (MIT), module/nn/decoder/hybrid_query_generator.py
# Copyright (c) 2026 MiyaLiu (SYD-MOTR changes only, LicenseRef-MITNC-1.1).

from collections import OrderedDict

import torch
import torch.nn as nn

from ..instance import TrackInstances
from ..common import FFN, MLP, bias_init_with_prob
from ..common.transformer import CrossAttention, MultiheadSelfAttention
from ..common.spatiotemporal_embedding import RandomFourierEncoder, SpatioTemporalEmbedding


class HybridQPNBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dim_feedforward: int, dropout: float = 0.0):
        super().__init__()
        self.self_attn = MultiheadSelfAttention(hidden_dim, num_heads, dropout=dropout)
        self.cross_attn = CrossAttention(
            embedding_dim=hidden_dim,
            num_heads=num_heads,
            downsample_rate=1,
            dropout=dropout,
            kv_in_dim=hidden_dim,
        )
        self.ffn = FFN(d_model=hidden_dim, dim_feedforward=dim_feedforward, activation="gelu", dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        tgt_mask: torch.Tensor | None,
        memory: torch.Tensor,
        memory_mask: torch.Tensor | None,
        tgt_pos: torch.Tensor,
        mem_pos: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sa_out, _ = self.self_attn(x=x, pos=tgt_pos, key_padding_mask=tgt_mask, need_weights=False)
        x = self.norm1(x + sa_out)

        q = x + tgt_pos
        k = memory + mem_pos
        ca_out = self.cross_attn(q, k, memory, memory_mask, attn_mask)
        x = self.norm2(x + ca_out)

        x = self.ffn(x)
        return x


class HybridQueryGenerator(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 256,
        ffn_dim: int = 1024,
        num_queries: int = 300,
        num_classes: int = 80,
        num_blocks: int = 3,
        num_heads: int = 8,
        num_learnable_memory: int = 32,
        num_temporal_bins: int = 32,
        dropout: float = 0.0,
        eps: float = 1e-5,
        qpn_interact_max_state: int = 1,
        init_feat_level: int = -1,
        init_feat_levels: list[int] | tuple[int, ...] | None = None,
        active_learnable_memory: int | None = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        self.num_classes = num_classes
        self.num_learnable_memory = int(num_learnable_memory)
        self.eps = eps
        self.qpn_interact_max_state = int(qpn_interact_max_state)
        self.init_feat_level = int(init_feat_level)
        self.init_feat_levels = self._normalize_init_feat_levels(init_feat_level, init_feat_levels)
        self.active_learnable_memory = self._resolve_active_learnable_memory(active_learnable_memory)

        self.enc_output = nn.Sequential(
            OrderedDict(
                [
                    ("proj", nn.Linear(hidden_dim, hidden_dim)),
                    ("norm", nn.LayerNorm(hidden_dim)),
                ]
            )
        )
        self.layers = nn.ModuleList(
            [HybridQPNBlock(hidden_dim, num_heads, ffn_dim, dropout) for _ in range(num_blocks)]
        )
        self.enc_score_head = nn.Linear(hidden_dim, num_classes)
        self.enc_bbox_head = MLP(hidden_dim, hidden_dim, 4, 3)

        self.feats_pos_encoder = RandomFourierEncoder(input_dim=4, hidden_dim=hidden_dim)
        self.st_embedding = SpatioTemporalEmbedding(
            hidden_dim=hidden_dim,
            num_temporal_bins=num_temporal_bins,
            spatial_encoder=self.feats_pos_encoder,
        )

        self.learnable_memory = nn.Parameter(torch.zeros(num_learnable_memory, hidden_dim))
        self.learnable_pos_embed = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.learnable_time_embed = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.register_buffer(
            "learnable_mask",
            torch.zeros(1, self.num_learnable_memory, dtype=torch.bool),
            persistent=False,
        )
        if self.active_learnable_memory < self.num_learnable_memory:
            generator = torch.Generator().manual_seed(torch.initial_seed())
            active_indices = (
                torch.randperm(self.num_learnable_memory, generator=generator)[: self.active_learnable_memory]
                .sort()
                .values.tolist()
            )
        else:
            active_indices = list(range(self.num_learnable_memory))
        self.active_learnable_indices = tuple(int(idx) for idx in active_indices)

        self._reset_parameters()

    def _reset_parameters(self):
        bias = bias_init_with_prob(0.01)
        nn.init.xavier_uniform_(self.enc_output[0].weight)
        nn.init.constant_(self.enc_output[0].bias, 0.0)
        nn.init.constant_(self.enc_score_head.bias, bias)
        nn.init.constant_(self.enc_bbox_head.layers[-1].weight, 0.0)
        nn.init.constant_(self.enc_bbox_head.layers[-1].bias, 0.0)

        nn.init.normal_(self.learnable_memory, std=0.02)
        nn.init.normal_(self.learnable_pos_embed, std=0.02)
        nn.init.constant_(self.learnable_time_embed, 0.0)

    @staticmethod
    def _normalize_init_feat_levels(
        init_feat_level: int,
        init_feat_levels: int | list[int] | tuple[int, ...] | None,
    ) -> tuple[int, ...]:
        if init_feat_levels is None:
            return (int(init_feat_level),)
        if isinstance(init_feat_levels, int):
            return (int(init_feat_levels),)
        if len(init_feat_levels) == 0:
            raise ValueError("HybridQueryGenerator init_feat_levels must not be empty.")

        levels = tuple(int(x) for x in init_feat_levels)
        if len(set(levels)) != len(levels):
            raise ValueError(f"HybridQueryGenerator init_feat_levels has duplicates: {levels}")
        return levels

    def _resolve_active_learnable_memory(self, active_learnable_memory: int | None) -> int:
        if self.num_learnable_memory < 0:
            raise ValueError(f"num_learnable_memory must be >= 0, got {self.num_learnable_memory}")

        if active_learnable_memory is None:
            return self.num_learnable_memory

        active = int(active_learnable_memory)
        if active < 0:
            raise ValueError(f"active_learnable_memory must be >= 0, got {active}")
        if active > self.num_learnable_memory:
            raise ValueError(
                f"active_learnable_memory={active} exceeds num_learnable_memory={self.num_learnable_memory}"
            )
        return active

    def _generate_anchors(self, spatial_shapes: torch.Tensor, device: torch.device, grid_size: float = 0.05):
        if spatial_shapes.ndim != 2 or spatial_shapes.shape[0] < 1 or spatial_shapes.shape[1] != 2:
            raise ValueError(
                "HybridQueryGenerator expects spatial_shapes as [num_levels, 2], " f"got {tuple(spatial_shapes.shape)}"
            )

        anchors = []
        for lvl_shape in spatial_shapes:
            h_i = int(lvl_shape[0].item())
            w_i = int(lvl_shape[1].item())
            yy, xx = torch.meshgrid(torch.arange(h_i, device=device), torch.arange(w_i, device=device), indexing="ij")
            xy = torch.stack([xx, yy], dim=-1)
            xy = (xy.unsqueeze(0) + 0.5) / torch.tensor([w_i, h_i], dtype=torch.float32, device=device)
            wh = torch.full_like(xy, grid_size)
            anchors.append(torch.cat([xy, wh], dim=-1).reshape(1, h_i * w_i, 4))

        anchors = torch.cat(anchors, dim=1)
        anchors = torch.logit(anchors.clamp(self.eps, 1 - self.eps))
        return anchors

    def _encode_branch(self, tokens: torch.Tensor, token_mask: torch.Tensor, anchors_base: torch.Tensor):
        valid_tokens = ~token_mask.unsqueeze(-1)
        encoded = self.enc_output(tokens * valid_tokens.to(tokens.dtype))
        logits = self.enc_score_head(encoded)
        bbox = self.enc_bbox_head(encoded) + anchors_base
        return encoded, logits, bbox

    @staticmethod
    def _gather_topk(contents: torch.Tensor, logits: torch.Tensor, anchors: torch.Tensor, k: int):
        n = logits.shape[1]
        if n == 0 or k <= 0:
            b = logits.shape[0]
            return (
                contents.new_zeros((b, 0, contents.shape[-1])),
                logits.new_zeros((b, 0, logits.shape[-1])),
                anchors.new_zeros((b, 0, anchors.shape[-1])),
            )

        k = min(k, n)
        scores = logits.squeeze(-1) if logits.shape[-1] == 1 else logits.max(-1).values
        topk_idx = scores.topk(k, dim=-1).indices

        def gather(x: torch.Tensor):
            return x.gather(1, topk_idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))

        return gather(contents), gather(logits), gather(anchors)

    @staticmethod
    def _pad_to_len(contents: torch.Tensor, logits: torch.Tensor, anchors: torch.Tensor, target_len: int):
        b, cur, d = contents.shape
        mask = torch.zeros((b, target_len), dtype=torch.bool, device=contents.device)
        if cur >= target_len:
            return contents[:, :target_len], logits[:, :target_len], anchors[:, :target_len], mask

        pad = target_len - cur
        mask[:, cur:] = True
        contents = torch.cat([contents, contents.new_zeros((b, pad, d))], dim=1)
        logits = torch.cat([logits, logits.new_full((b, pad, logits.shape[-1]), -1e8)], dim=1)
        anchors = torch.cat([anchors, anchors.new_zeros((b, pad, anchors.shape[-1]))], dim=1)
        return contents, logits, anchors, mask

    def _resolve_init_level_indices(self, num_levels: int) -> tuple[int, ...]:
        resolved: list[int] = []
        for raw_idx in self.init_feat_levels:
            level_idx = int(raw_idx)
            if level_idx < 0:
                level_idx += num_levels
            if level_idx < 0 or level_idx >= num_levels:
                raise ValueError(
                    f"HybridQueryGenerator init_feat_levels={self.init_feat_levels} "
                    f"contains out-of-range index {raw_idx} for {num_levels} levels"
                )
            resolved.append(level_idx)
        if len(set(resolved)) != len(resolved):
            raise ValueError(
                f"HybridQueryGenerator init_feat_levels={self.init_feat_levels} "
                f"resolves to duplicated levels {tuple(resolved)}"
            )
        return tuple(resolved)

    def _select_init_tokens(
        self,
        features: torch.Tensor,
        features_mask: torch.Tensor,
        spatial_shapes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_levels = int(spatial_shapes.shape[0])
        level_indices = self._resolve_init_level_indices(num_levels)
        level_lens = (spatial_shapes[:, 0] * spatial_shapes[:, 1]).to(dtype=torch.long, device=features.device)
        level_ends = torch.cumsum(level_lens, dim=0)
        feat_slices = []
        mask_slices = []
        shape_slices = []
        for level_idx in level_indices:
            level_end = int(level_ends[level_idx].item())
            level_len = int(level_lens[level_idx].item())
            level_start = level_end - level_len
            feat_slices.append(features[:, level_start:level_end, :])
            mask_slices.append(features_mask[:, level_start:level_end])
            shape_slices.append(spatial_shapes[level_idx : level_idx + 1])

        # Concatenate the configured HQG seed levels in yaml order so ablations can
        # compare single-level and multi-level image priors without changing encoder flattening.
        init_feats = torch.cat(feat_slices, dim=1)
        init_mask = torch.cat(mask_slices, dim=1)
        init_shapes = torch.cat(shape_slices, dim=0).to(device=features.device)
        return init_feats, init_mask, init_shapes

    def forward(
        self,
        features: torch.Tensor,
        features_mask: torch.Tensor,
        spatial_shapes: torch.Tensor,
        trackers: list[TrackInstances],
        track_queries: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        valid_ratios: torch.Tensor,
        history_context: dict,
    ):
        b = features.shape[0]
        device = features.device
        low_feats, low_mask, low_shapes = self._select_init_tokens(features, features_mask, spatial_shapes)

        low_anchors = self._generate_anchors(low_shapes, device=device)
        low_pos_feat = low_anchors.sigmoid().clamp(0.0, 1.0)
        low_pos = self.feats_pos_encoder(low_pos_feat).expand(b, -1, -1)

        inter_mem = history_context["tokens"]
        inter_mask = history_context["mask"]
        inter_pos = self.st_embedding(
            boxes=history_context["boxes"], t_pos_idx=history_context["ages"], valid_mask=~inter_mask
        )
        if history_context["detach_tokens"]:
            inter_mem = inter_mem.detach()
        t_anchors, t_mem, t_mask = track_queries

        active_learnable_memory = self.active_learnable_memory
        # All HQG blocks share this subset, sampled once during model initialization.
        learn_pos = (self.learnable_pos_embed + self.learnable_time_embed).expand(b, active_learnable_memory, -1)
        learn_mask = self.learnable_mask[:, :active_learnable_memory].expand(b, -1)
        active_learnable_indices = torch.as_tensor(
            self.active_learnable_indices,
            device=self.learnable_memory.device,
            dtype=torch.long,
        )
        learn_main = self.learnable_memory.index_select(0, active_learnable_indices).unsqueeze(0).expand(b, -1, -1)
        main_mem = torch.cat([inter_mem, learn_main], dim=1)
        main_mem_pos = torch.cat([inter_pos, learn_pos], dim=1)
        main_mem_mask = torch.cat([inter_mask, learn_mask], dim=1)

        mem, mem_pos, mem_mask = main_mem, main_mem_pos, main_mem_mask

        tokens = low_feats
        for layer in self.layers:
            tokens = layer(tokens, low_mask, mem, mem_mask, low_pos, mem_pos)
        main_tokens = tokens[:b]

        main_enc, main_logits_all, main_bbox_all = self._encode_branch(main_tokens, low_mask[:b], low_anchors)

        main_contents, main_logits, main_anchors = self._gather_topk(
            main_enc, main_logits_all, main_bbox_all, self.num_queries
        )
        main_contents, main_logits, main_anchors, main_mask = self._pad_to_len(
            main_contents, main_logits, main_anchors, self.num_queries
        )

        combined_contents = torch.cat([main_contents.detach(), t_mem], dim=1)
        combined_anchors = torch.cat([main_anchors.detach(), t_anchors], dim=1)
        combined_mask = torch.cat([main_mask, t_mask], dim=1)
        num_det, num_tracks = main_anchors.shape[1], t_anchors.shape[1]
        total = num_det + num_tracks
        attn_mask = torch.zeros((total, total), dtype=torch.bool, device=device)
        meta = {
            "split": [0, num_det],
            "query_nums": [0, num_det, num_tracks],
            "decoder_query_mask": combined_mask,
        }
        return combined_contents, combined_anchors, attn_mask, combined_mask, meta
