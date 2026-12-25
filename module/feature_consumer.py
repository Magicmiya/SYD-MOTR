# SYD-MOTR - Query decoding and track updates
# SPDX-FileCopyrightText: 2026 MiyaLiu
# SPDX-License-Identifier: LicenseRef-MITNC-1.1

"""Query generation, decoding, memory extraction and lifecycle updates."""

import torch
import torch.nn as nn


class FeatureConsumer(nn.Module):
    def __init__(self, query_generator, decoder, life_cycle, memory_token_extractor=None):
        super().__init__()
        self.query_generator = query_generator
        self.decoder = decoder
        self.memory_token_extractor = memory_token_extractor
        self.life_cycle = life_cycle

    @property
    def uqg(self):
        return self.query_generator

    @property
    def lam(self):
        return self.memory_token_extractor

    @property
    def lcm(self):
        return self.life_cycle

    @staticmethod
    def flatten_features(features, masks):
        values = torch.cat([feature.flatten(2).transpose(1, 2) for feature in features], dim=1)
        padding = torch.cat([mask.flatten(1) for mask in masks], dim=1)
        shapes = torch.as_tensor([x.shape[-2:] for x in features], dtype=torch.long, device=values.device)
        ratios = torch.stack(
            [
                torch.stack(((~mask[:, 0, :]).sum(1) / mask.shape[2], (~mask[:, :, 0]).sum(1) / mask.shape[1]), dim=-1)
                for mask in masks
            ],
            dim=1,
        )
        return values, padding, shapes, ratios

    def forward(self, features, feature_mask, tracks):
        values, padding, shapes, ratios = self.flatten_features(features, feature_mask)
        contents, anchors, attention, mask, meta = self.uqg(
            features=values,
            features_mask=padding,
            spatial_shapes=shapes,
            valid_ratios=ratios,
            trackers=tracks,
        )
        tracks = meta["tracks"]
        out = self.decoder(values, padding, shapes, ratios, contents, anchors, attention, mask, meta)
        states = out.pop("states")
        inputs = {
            "decoder_tokens": states["tokens"],
            "reference_points": states["reference_points"],
            "features": values,
            "features_spatial_shapes": shapes,
            "valid_ratios": ratios,
            "query_mask": meta.get("decoder_query_mask", mask),
            "feats_padding_mask": padding,
        }
        memory = self.lam(query_pos_head=self.decoder.query_pos_head, **inputs)
        record_ids = torch.full_like(mask[:, meta["split"][0] :], -1, dtype=torch.long)
        out["data"]["main_outputs"].update(
            memory_token=memory[None, :, meta["split"][0] :], memory_record_ids=record_ids[None]
        )
        return self.lcm(tracks, out)
