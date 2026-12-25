# SYD-MOTR - Shared observation history for UQG
# SPDX-FileCopyrightText: 2026 MiyaLiu
# SPDX-License-Identifier: LicenseRef-MITNC-1.1

"""Normalize track history without exposing instance storage to detection generators."""

import torch


def build_track_history(tracks, hidden_dim, device, *, mode, max_state, max_age=None):
    if max_age is not None and (mode != "standard" or not isinstance(max_age, int) or max_age < 0):
        raise ValueError("A DQG history limit requires Standard memory and a nonnegative integer")
    chunks = []
    for track in tracks:
        keep = torch.ones(len(track), dtype=torch.bool, device=device)
        if max_state is not None:
            keep = track.states <= max_state
        idx = keep.nonzero(as_tuple=False).flatten()
        count = track.memory_len if max_age is None else min(track.memory_len, max_age)
        age = torch.arange(count, device=device)
        slots = (track.memory_write_ptr[idx, None] - 1 - age[None]) % track.memory_len
        valid = age[None] < track.memory_valid_cnt[idx, None].clamp(max=track.memory_len)
        tokens = track.memory_tokens[idx].gather(1, slots[..., None].expand(-1, -1, hidden_dim))[valid]
        boxes = track.memory_boxes[idx].gather(1, slots[..., None].expand(-1, -1, 4))[valid]
        ages = age[None].expand_as(valid)[valid]
        chunks.append((tokens, boxes, ages))
    count = max((len(x[0]) for x in chunks), default=0)
    tokens = torch.zeros(len(tracks), count, hidden_dim, device=device)
    boxes = torch.zeros(len(tracks), count, 4, device=device)
    ages = torch.zeros(len(tracks), count, dtype=torch.long, device=device)
    mask = torch.ones(len(tracks), count, dtype=torch.bool, device=device)
    for b, (values, refs, times) in enumerate(chunks):
        n = len(values)
        tokens[b, :n], boxes[b, :n], ages[b, :n] = values, refs, times
        mask[b, :n] = False
    return {"tokens": tokens, "boxes": boxes, "ages": ages, "mask": mask, "detach_tokens": mode == "standard"}
