# SYD-MOTR - Online tracking model
# SPDX-FileCopyrightText: 2026 MiyaLiu
# SPDX-License-Identifier: LicenseRef-MITNC-1.1

"""SYD-MOTR for single-stream online tracking."""

import torch
import torch.nn as nn

from .checkpoint import remap_checkpoint_module_keys
from .feature_consumer import FeatureConsumer
from .feature_extractor import FeatureExtractor
from .nn import build_backbone, build_decoder, build_encoder
from .nn.instance import TrackInstances
from .nn.life_cycle_management import LifeCycleManagement
from .nn.memory_token_extractor import LookAgainMemory
from .nn.query_generator import build as build_query_generator


# The three checkpoints share the same architecture and temporal table sizes.
ARCHITECTURE = {
    "Backbone": dict(depth=50, variant="d", return_idx=[1, 2, 3], num_stages=4, freeze_norm=True),
    "Encoder": dict(
        feature_levels=3, in_channels=[512, 1024, 2048], feat_strides=[8, 16, 32],
        use_group_norm=False, use_padding_mask=True, hidden_dim=256, use_encoder_idx=[2],
        num_encoder_layers=1, nhead=8, dim_feedforward=1024, enc_act="gelu",
        pe_temperature=20, batch_norm="normal", expansion=1.0, depth_mult=1, act="gelu",
    ),
    "Decoder": dict(
        self_attn_mode=3, num_classes=1, activation="gelu", feat_levels=3, hidden_dim=256,
        num_points=4, use_sine_pos=False, use_query_scale=True, num_layers=6, nhead=8,
        merge_det_track_layer=1, cross_attn_method="CUDA", eval_idx=-1,
    ),
    "memory_capacity": 16,
}
TEMPORAL_SLOTS = 7


class SYDMOTR(nn.Module):
    def __init__(self, feature_extractor, feature_consumer, hidden_dim=256, num_classes=1):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.feature_consumer = feature_consumer
        self.hidden_dim, self.num_classes = hidden_dim, num_classes

    @property
    def life_cycle(self):
        return self.feature_consumer.life_cycle

    def start_sequence(self, width, height):
        """Reset identities, frame indices and memory before the first frame."""
        device = next(self.parameters()).device
        self.life_cycle.init_a_clip(batch=None, device=device)
        query = self.feature_consumer.uqg.tracking_query_generator
        return [TrackInstances(
            frame_height=height, frame_width=width, hidden_dim=self.hidden_dim,
            num_classes=self.num_classes, device=device, memory_len=self.life_cycle.runtime_memory_len,
            longterm_memory_len=query.num_longterm_memory,
        )]

    @torch.no_grad()
    def forward(self, frames, tracks):
        features, masks = self.feature_extractor(frames)
        return self.feature_consumer(features=features, feature_mask=masks, tracks=tracks)


def build_module(config):
    if config["Inference"]["tqg_temporal_reuse"] != "pair":
        raise ValueError("The published benchmarks use Pair reuse.")
    cfg = ARCHITECTURE
    hidden = cfg["Decoder"]["hidden_dim"]
    extractor = FeatureExtractor(
        build_backbone(cfg), build_encoder(cfg), feat_channels=[hidden] * 3,
        hidden_dim=hidden, feat_levels=3, norm_style="freeze_BN", norm_groups=32,
    )
    query = build_query_generator(cfg)
    decoder = build_decoder(cfg)
    layer = decoder.decoder.layers[0]
    memory = LookAgainMemory(
        hidden, layer.cross_attn, layer.dropout2, layer.norm2, position_emb_mode=decoder.position_emb_mode
    )
    lifecycle = LifeCycleManagement(
        **config["Life_cycle_management"], memory_capacity=cfg["memory_capacity"],
        runtime_memory_len=2 * TEMPORAL_SLOTS,
    )
    consumer = FeatureConsumer(query, decoder, lifecycle, memory)
    return SYDMOTR(extractor, consumer, hidden).eval()


def load_checkpoint(model, path):
    """Read a tensor dictionary without modifying the checkpoint on disk."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    weights = payload.get("model", payload)
    model.load_state_dict(remap_checkpoint_module_keys(weights), strict=True)
    query = model.feature_consumer.uqg
    temporal = query.tracking_query_generator.spatiotemporal_embedding
    temporal.set_inference_temporal_reuse(stride=2, slot_count=TEMPORAL_SLOTS)
    query.inference_history_limit = TEMPORAL_SLOTS
    for embedding in (temporal, query.st_embedding):
        embedding.copy_temporal_tail(TEMPORAL_SLOTS, capacity=model.life_cycle.memory_capacity)
    return model.eval()
