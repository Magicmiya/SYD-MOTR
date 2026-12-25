# Modified for SYD-MOTR - RDSA integration and query masks
# Copyright (c) 2026 MiyaLiu (SYD-MOTR changes only, LicenseRef-MITNC-1.1).
"""Copyright(c) 2023 lyuwenyu. All Rights Reserved."""

# Modified from RT-DETRv2 (https://github.com/zheli-hub/RT-DETRv2)

import copy
import inspect

import torch
import torch.nn as nn
import torch.nn.init as init
from typing import Any

from ..common import inverse_sigmoid, bias_init_with_prob
from ..common import FFN, MLP
from ..common.box_position import box_position_input, build_box_position_head, resolve_position_mode
from ..common.transformer import build_ms_deformable_attention
from ..common.dual_branch_attention import BranchMask, DualBranchAttentionContext, RoleDecoupledSelfAttention


def _prepare_branch_mask(
    mask: torch.Tensor, padding: torch.Tensor | None, batch_size: int, num_heads: int,
    query_padding: torch.Tensor | None = None,
) -> BranchMask:
    query_size, key_size = mask.shape[-2:]
    if mask.ndim == 2:
        mask = mask[None].expand(batch_size * num_heads, -1, -1).clone()
    else:
        mask = mask.clone()
    if padding is not None:
        keys = padding[:, None, None, :].expand(-1, num_heads, query_size, -1)
        keys = keys.reshape(batch_size * num_heads, query_size, key_size)
        mask = mask | keys if mask.dtype == torch.bool else mask.masked_fill(keys, float("-inf"))
    blocked = mask if mask.dtype == torch.bool else torch.isneginf(mask)
    empty = blocked.all(dim=-1)
    mask = mask.masked_fill(empty[..., None], False if mask.dtype == torch.bool else 0.0)
    invalid = empty.reshape(batch_size, num_heads, query_size).any(dim=1)
    if query_padding is not None:
        invalid = invalid | query_padding
    return BranchMask(mask, invalid)


def prepare_dbqa_context(
    mode: int,
    num_heads: int,
    x: torch.Tensor,
    split: list[int] | tuple[int, int],
    attn_mask: torch.Tensor | None = None,
    key_padding_mask: torch.Tensor | None = None,
) -> DualBranchAttentionContext | None:
    """Build masks once, outside the decoder, and reuse them in all joint layers."""
    if mode == 1:
        return None
    batch_size, size = x.shape[:2]
    prefix_end, track_start = map(int, split)
    if not 0 <= prefix_end <= track_start <= size:
        raise ValueError(f"Invalid query split {split} for {size} queries")
    if track_start == size:
        return None
    if attn_mask is None:
        attn_mask = torch.zeros(size, size, dtype=torch.bool, device=x.device)
    elif attn_mask.shape not in ((size, size), (batch_size * num_heads, size, size)):
        raise ValueError(f"Unsupported DBQA attention mask shape {tuple(attn_mask.shape)}")
    first = attn_mask.clone()
    if mode in (2, 3, 5):
        block = True if attn_mask.dtype == torch.bool else float("-inf")
        first[..., track_start:, :track_start] = block
        if mode == 5:
            first[..., prefix_end:track_start, track_start:] = block
    # RE excludes DN and reads only D, except in the full-context control.
    key_end = size if mode == 4 else track_start
    second = attn_mask[..., track_start:, prefix_end:key_end]
    keys_padding = key_padding_mask[:, prefix_end:key_end] if key_padding_mask is not None else None
    tracks_padding = key_padding_mask[:, track_start:] if key_padding_mask is not None else None
    return DualBranchAttentionContext(
        track_start, prefix_end, key_end,
        _prepare_branch_mask(first, key_padding_mask, batch_size, num_heads, key_padding_mask),
        _prepare_branch_mask(second, keys_padding, batch_size, num_heads, tracks_padding),
    )


class TransformerDecoderLayer(nn.Module):
    @property
    def rdsa(self):
        return self.self_attn

    def __init__(
        self,
        d_model=256,
        n_head=8,
        dim_feedforward=1024,
        dropout=0.0,
        activation="relu",
        n_levels=4,
        n_points: int = 4,
        cross_attn_method="default",
        self_attn_mode=1,
    ):
        super(TransformerDecoderLayer, self).__init__()

        # --- self attention
        self.self_attn = RoleDecoupledSelfAttention(d_model, n_head, dropout=dropout, mode=self_attn_mode)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # --- cross attention
        self.cross_attn = build_ms_deformable_attention(
            embed_dim=d_model,
            num_heads=n_head,
            num_levels=n_levels,
            num_points=n_points,
            method=cross_attn_method,
            sigmoid_attn=False,
            visualize=False,
        )
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # ffn
        self.ffn = FFN(d_model, dim_feedforward, activation=activation, dropout=dropout)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward(
        self,
        query,
        reference_points,
        feats,
        feats_spatial_shapes,
        attn_mask=None,
        feats_mask=None,
        query_padding_mask=None,
        query_pos_embed=None,
        need_weights: bool = True,
        sa_context=None,
    ):
        query, _ = self.rdsa.track_read(query, query_pos_embed, sa_context)

        # self attention
        query2, _ = self.rdsa(
            x=query,
            pos=query_pos_embed,
            attn_mask=attn_mask,
            key_padding_mask=query_padding_mask,
            need_weights=False,
            sa_context=sa_context,
        )
        query = query + self.dropout1(query2)
        query = self.norm1(query)

        # cross attention
        query2, attn_info = self.cross_attn(
            query=self.with_pos_embed(query, query_pos_embed),
            reference_points=reference_points,
            value=feats,
            value_spatial_shapes=feats_spatial_shapes,
            value_mask=feats_mask,
            need_weights=need_weights,
        )
        query = query + self.dropout2(query2)
        query = self.norm2(query)

        # ffn
        query = self.ffn(query)
        return query, attn_info


class TransformerDecoder(nn.Module):
    def __init__(
        self,
        hidden_dim,
        decoder_layer,
        num_layers,
        eval_idx=-1,
        merge_det_track_layer=1,
        use_sine_pos=None,
        use_query_scale=False,
        state_layers=1,
        position_emb_mode=None,
    ):
        super(TransformerDecoder, self).__init__()
        self.merge_det_track_layer = merge_det_track_layer
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.eval_idx = eval_idx if eval_idx >= 0 else num_layers + eval_idx
        self.position_emb_mode = resolve_position_mode(position_emb_mode, use_sine_pos)
        self.use_sine_pos = self.position_emb_mode != "raw"
        self.use_query_scale = use_query_scale
        self.state_layers = state_layers

    @staticmethod
    def _freeze_track_ref_points(next_ref_bbox, ref_points_detach, det_end):
        return torch.cat((next_ref_bbox[:, :det_end, :], ref_points_detach[:, det_end:, :]), dim=1)

    def _refine_reference_points(
        self,
        inter_bias,
        ref_points_detach,
        valid_ratios_4d,
        freeze_track_refs,
        det_end,
    ):
        inter_bias_global = inter_bias / valid_ratios_4d[:, None, :]
        base_box_detach = inverse_sigmoid(ref_points_detach)

        next_ref_bbox = torch.sigmoid(base_box_detach + inter_bias_global)
        if freeze_track_refs:
            next_ref_bbox = self._freeze_track_ref_points(next_ref_bbox, ref_points_detach, det_end)

        return next_ref_bbox

    def _collect_layer_outputs(
        self, layer_idx, output, next_ref_bbox, score_head, dec_out_logits, dec_out_bboxes
    ):
        if layer_idx == self.eval_idx:
            dec_out_logits.append(score_head[layer_idx](output))
            dec_out_bboxes.append(next_ref_bbox)

    def forward(
        self,
        contents,
        anchors,
        features,
        features_spatial_shapes,
        valid_ratios,
        token_start_idx,
        bbox_head,
        score_head,
        query_pos_head,
        query_scale_head=None,
        attn_mask=None,
        query_mask=None,
        feats_padding_mask=None,
        sa_context=None,
    ):
        dec_out_bboxes = []
        dec_out_logits = []
        query_states, reference_states = [], []
        det_end = token_start_idx[1]
        merge_from = self.merge_det_track_layer
        valid_ratios_4d = torch.cat([valid_ratios, valid_ratios], -1)
        valid_ratios_lvl0_4d = valid_ratios_4d[:, 0, :]
        if attn_mask is None:
            det_attn_mask = None
        elif attn_mask.ndim == 2:
            det_attn_mask = attn_mask[:det_end, :det_end]
        elif attn_mask.ndim == 3:
            det_attn_mask = attn_mask[:, :det_end, :det_end]
        else:
            raise ValueError(f"Unsupported decoder attention mask shape {tuple(attn_mask.shape)}")
        det_query_mask = query_mask[:, :det_end] if query_mask is not None else None

        joint_attn_mask = sa_context.first.attention if sa_context is not None else attn_mask
        joint_query_mask = None if sa_context is not None else query_mask
        output = contents
        ref_points_detach = torch.sigmoid(anchors)
        for i, layer in enumerate(self.layers):
            ref_points_input = ref_points_detach[:, :, None] * valid_ratios_4d[:, None]
            merge_det_track = i >= merge_from
            query_pos_embed = query_pos_head(box_position_input(
                self.position_emb_mode, ref_points_detach, ref_points_input[:, :, 0], self.hidden_dim
            ))
            scale_position = i > 0 if self.position_emb_mode == "memotr_dab" else merge_det_track
            if scale_position and self.use_query_scale and query_scale_head is not None:
                query_pos_embed = query_scale_head(output) * query_pos_embed
            if merge_det_track:
                output, layer_attn_info = layer(
                    query=output,
                    query_pos_embed=query_pos_embed,
                    attn_mask=joint_attn_mask,
                    query_padding_mask=joint_query_mask,
                    feats=features,
                    feats_spatial_shapes=features_spatial_shapes,
                    feats_mask=feats_padding_mask,
                    reference_points=ref_points_input,
                    need_weights=i == 0 and det_end > 0,
                    sa_context=sa_context,
                )
            else:
                output_det, layer_attn_info = layer(
                    query=output[:, :det_end, :],
                    query_pos_embed=query_pos_embed[:, :det_end, :],
                    attn_mask=det_attn_mask,
                    query_padding_mask=det_query_mask,
                    feats=features,
                    feats_spatial_shapes=features_spatial_shapes,
                    feats_mask=feats_padding_mask,
                    reference_points=ref_points_input[:, :det_end, :, :],
                    need_weights=i == 0 and det_end > 0,
                )
                output = torch.cat((output_det, output[:, det_end:, :]), dim=1)

            # Refine detection boxes before tracking queries join the decoder.
            inter_bias = bbox_head[i](output)  # logical offset in valid region coordinate system
            freeze_track_refs = i < merge_from
            next_ref_bbox = self._refine_reference_points(
                inter_bias=inter_bias,
                ref_points_detach=ref_points_detach,
                valid_ratios_4d=valid_ratios_lvl0_4d,
                freeze_track_refs=freeze_track_refs,
                det_end=det_end,
            )

            self._collect_layer_outputs(
                layer_idx=i,
                output=output,
                next_ref_bbox=next_ref_bbox,
                score_head=score_head,
                dec_out_logits=dec_out_logits,
                dec_out_bboxes=dec_out_bboxes,
            )

            ref_points_detach = next_ref_bbox.detach()
            if i >= self.num_layers - self.state_layers:
                query_states.append(output)
                reference_states.append(ref_points_detach)

        return (
            torch.stack(dec_out_bboxes),
            torch.stack(dec_out_logits),
            torch.stack(query_states),
            torch.stack(reference_states),
        )


class RTDETRTransformerv2(nn.Module):
    """Decoder layers and prediction heads over prepared features and queries."""

    def __init__(
        self,
        num_classes=80,
        hidden_dim=256,
        feat_levels=3,
        num_points=4,
        num_layers=6,
        nhead=8,
        dim_feedforward=1024,
        dropout=0.0,
        activation="relu",
        merge_det_track_layer=1,
        cross_attn_method="default",
        eval_idx=-1,
        use_sine_pos=None,
        use_query_scale=False,
        state_layers=1,
        self_attn_mode=1,
        position_emb_mode=None,
    ):
        super().__init__()
        if not 1 <= state_layers <= num_layers:
            raise ValueError("Requested state layers must fit the decoder depth")
        self.hidden_dim, self.nhead = hidden_dim, nhead
        self.self_attn_mode = self_attn_mode
        self.position_emb_mode = resolve_position_mode(position_emb_mode, use_sine_pos)
        self.use_sine_pos = self.position_emb_mode != "raw"
        self.query_pos_head = build_box_position_head(self.position_emb_mode, hidden_dim)
        self.query_scale = MLP(hidden_dim, hidden_dim, hidden_dim, 2) if use_query_scale else None
        self.dec_score_head = nn.ModuleList([nn.Linear(hidden_dim, num_classes) for _ in range(num_layers)])
        self.dec_bbox_head = nn.ModuleList([MLP(hidden_dim, hidden_dim, 4, 3) for _ in range(num_layers)])
        layer = TransformerDecoderLayer(
            hidden_dim, nhead, dim_feedforward, dropout, activation, feat_levels, num_points, cross_attn_method,
            self_attn_mode,
        )
        self.decoder = TransformerDecoder(
            hidden_dim, layer, num_layers, eval_idx, merge_det_track_layer, use_query_scale=use_query_scale,
            state_layers=state_layers, position_emb_mode=self.position_emb_mode,
        )
        for head in (self.query_pos_head, self.query_scale):
            if head is not None:
                for linear in head.layers:
                    init.xavier_uniform_(linear.weight)
        for cls, reg in zip(self.dec_score_head, self.dec_bbox_head):
            init.constant_(cls.bias, bias_init_with_prob(0.01))
            init.constant_(reg.layers[-1].weight, 0)
            init.constant_(reg.layers[-1].bias, 0)

    def forward(
        self,
        features,
        features_mask,
        spatial_shapes,
        valid_ratios,
        contents,
        anchors,
        attn_mask,
        query_mask,
        meta,
    ):
        decoder_mask = meta.get("decoder_query_mask", query_mask)
        sa_context = prepare_dbqa_context(
            self.self_attn_mode, self.nhead, contents, meta["split"], attn_mask, decoder_mask
        )
        args = (
            contents,
            anchors,
            features,
            spatial_shapes,
            valid_ratios,
            meta["split"],
            self.dec_bbox_head,
            self.dec_score_head,
            self.query_pos_head,
            self.query_scale,
            attn_mask,
            decoder_mask,
            features_mask,
            sa_context,
        )
        out_bboxes, out_logits, tokens, references = self.decoder(*args)
        prefix_end = meta["split"][0]
        main = slice(prefix_end, None)
        mask = query_mask[:, main]
        data = {
            "main_outputs": {"logits": out_logits[-1:, :, main], "bbox": out_bboxes[-1:, :, main], "mask": mask[None]}
        }
        if self.decoder.state_layers > 1:
            data["main_outputs"].update(queries=tokens[:, :, main], reference_points=references[:, :, main])
        nums = meta["query_nums"]
        out = {
            "data": data,
            "meta": {
                "query_nums": dict(zip(("prefix", "det", "track"), nums)),
            },
            "states": {"tokens": tokens[-1], "reference_points": references[-1]},
        }
        return out


def build(config):
    values = dict(config["Decoder"])
    return RTDETRTransformerv2(
        **{k: v for k, v in values.items() if k in inspect.signature(RTDETRTransformerv2).parameters}
    )
