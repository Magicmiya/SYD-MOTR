# SYD-MOTR - Box position encoding for the decoder and LAM
# SPDX-FileCopyrightText: 2026 MiyaLiu
# SPDX-License-Identifier: LicenseRef-MITNC-1.1

"""Decoder box positions shared by query decoding and look-again memory reads."""

from .Components import MLP
from .spatiotemporal_embedding import sine_position_embedding


def resolve_position_mode(mode, use_sine_pos=None):
    if mode is None:
        return "raw" if use_sine_pos is False else "sine"
    if mode not in ("raw", "sine", "memotr_dab"):
        raise ValueError(f"Unsupported Decoder.position_emb_mode: {mode!r}")
    if use_sine_pos is not None and mode != ("sine" if use_sine_pos else "raw"):
        raise ValueError("Specify position_emb_mode instead of a conflicting use_sine_pos")
    return mode


def build_box_position_head(mode, hidden_dim):
    if mode == "memotr_dab":
        return MLP(2 * hidden_dim, hidden_dim, hidden_dim, 2)
    return MLP(4 if mode == "raw" else hidden_dim, 2 * hidden_dim, hidden_dim, 2)


def box_position_input(mode, references, level_zero_references, hidden_dim):
    if mode == "raw":
        return references
    if mode == "memotr_dab":
        return sine_position_embedding(level_zero_references, 2 * hidden_dim)
    return sine_position_embedding(references, hidden_dim)
