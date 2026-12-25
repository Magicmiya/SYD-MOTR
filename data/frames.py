# SYD-MOTR - Evaluation resize
# Adapted from TAQ-MOTR (MIT), data/transforms_V2.py
# Copyright (c) 2026 MiyaLiu (SYD-MOTR changes only, LicenseRef-MITNC-1.1).

"""Enumerate complete sequences and reproduce the benchmark image transform."""

from pathlib import Path

import torch
import torchvision.transforms.v2 as v2
from PIL import Image
from torchvision.transforms.v2 import functional as F


DATASETS = {"DanceTrack": "DanceTrack", "SportsMOT": "SportMOT/dataset", "BFT": "BFT"}


def sequences(split_dir: Path, selected=None):
    videos = sorted(v for v in split_dir.iterdir() if (v / "img1").is_dir())
    if selected:
        missing = set(selected) - {v.name for v in videos}
        if missing:
            raise ValueError(f"Unknown sequences in {split_dir}: {sorted(missing)}")
        videos = [v for v in videos if v.name in selected]
    if not videos:
        raise FileNotFoundError(f"No sequences containing img1 in {split_dir}")
    return videos


def frame_paths(video):
    paths = sorted((video / "img1").glob("*.jpg"))
    if not paths or any(not p.stem.isdigit() or int(p.stem) != i for i, p in enumerate(paths, 1)):
        raise ValueError(f"Expected consecutive numbered JPG frames from 1 in {video / 'img1'}")
    return paths


class EvaluationResize:
    """Align each dimension down to a multiple of the feature stride."""

    def __init__(self, short_side, max_size):
        self.size_div = 32
        self.short_side = short_side // self.size_div * self.size_div
        self.max_size = max_size // self.size_div * self.size_div
        if min(self.short_side, self.max_size) <= 0:
            raise ValueError("Invalid image size after alignment")

    def __call__(self, image):
        min_size = self.short_side
        h, w = image.shape[-2:]
        if h > w:
            new_w = min_size
            new_h = (new_w * h / w) // self.size_div * self.size_div
            if new_h > self.max_size:
                new_h = self.max_size
                new_w = new_h * w / h // self.size_div * self.size_div
        else:
            new_h = min_size
            new_w = (new_h * w / h) // self.size_div * self.size_div
            if new_w > self.max_size:
                new_w = self.max_size
                new_h = new_w * h / w // self.size_div * self.size_div

        return F.resize(image, [int(new_h), int(new_w)], interpolation=F.InterpolationMode.BILINEAR, antialias=True)


def evaluation_transform(settings):
    resize = EvaluationResize(settings["eval_resize_scale"], settings["eval_max_size"])
    return v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), resize])


def read_image(path, transform):
    with Image.open(path) as image:
        return transform(image.convert("RGB")), image.size
