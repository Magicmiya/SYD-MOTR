# SYD-MOTR - Tracking speed benchmark
# SPDX-FileCopyrightText: 2026 MiyaLiu
# SPDX-License-Identifier: LicenseRef-MITNC-1.1

"""Synchronized DanceTrack forward benchmark for SYD-MOTR."""

import argparse
import csv
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.frames import frame_paths, sequences
from data.speed_transform import get_new_hw
from module import tensor_list_to_ntensor
from script.inference import export_tracks, load_config, load_tracker


def prepare(image, short_side, max_long):
    """The speed protocol resizes PIL images before normalization and stride padding."""
    rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    resized = F.resize(rgb, get_new_hw(rgb.size, short_side, max_long))
    tensor = F.normalize(F.to_tensor(resized), mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return tensor_list_to_ntensor([tensor.cuda()])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("datasets/DanceTrack"),
                        help="DanceTrack directory containing test/ and/or val/")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/dancetrack.yaml")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split", choices=["test", "val"], default="test")
    parser.add_argument("--sequences", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames-per-sequence", type=int, default=100, help="0 for all frames")
    parser.add_argument("--warmup", type=int, default=30, help="Number of warmup frames across the entire run")
    parser.add_argument("--short-side", type=int, default=800)
    parser.add_argument("--max-long", type=int, default=1536)
    parser.add_argument("--cpu-threads", type=int, default=16)
    args = parser.parse_args()
    if min(args.frames_per_sequence, args.warmup) < 0 or not 0 < args.short_side < args.max_long or args.cpu_threads < 1:
        parser.error("Invalid frame count, warmup, image size or thread count")
    return args


@torch.no_grad()
def main():
    args = parse_args()
    config = load_config(args.config)
    if config["dataset"] != "DanceTrack":
        raise ValueError("The paper speed protocol uses DanceTrack.")
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory. Found {args.output}")
    videos = sequences(args.data_root / args.split, args.sequences)
    torch.set_num_threads(args.cpu_threads)
    cv2.setNumThreads(1)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model = load_tracker(config, args.checkpoint, "cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    args.output.mkdir(parents=True)
    manifest = dict(
        method="SYD-MOTR", protocol_id="taq_forward_v1", parameters=sum(p.numel() for p in model.parameters()),
        split=args.split, frames_per_sequence=args.frames_per_sequence,
        warmup_global=args.warmup, short_side=args.short_side, max_long=args.max_long,
        precision="FP32", batch_size=1, cpu_threads=args.cpu_threads, gpu=torch.cuda.get_device_name(),
        torch_version=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
        memory_len=model.life_cycle.runtime_memory_len, dqg_history_limit=model.feature_consumer.uqg.inference_history_limit,
        config=config, sequences={},
    )
    processed = timed = 0
    seconds = 0.0
    with (args.output / "timings.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["sequence", "frame", "forward_seconds", "timed", "outputs", "input_height", "input_width"])
        for video in videos:
            paths = frame_paths(video)
            if args.frames_per_sequence:
                paths = paths[:args.frames_per_sequence]
            sequence_time = 0.0
            sequence_timed = 0
            for index, path in enumerate(paths):
                raw = cv2.imread(str(path))
                if raw is None:
                    raise OSError(f"Cannot decode {path}")
                if index == 0:
                    tracks = model.start_sequence(raw.shape[1], raw.shape[0])
                frames = prepare(raw, args.short_side, args.max_long)
                torch.cuda.synchronize()
                start = time.perf_counter()
                tracks = model(frames, tracks)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start

                result = export_tracks(tracks, config["Inference"])
                if not np.isfinite(result[:, 2:6]).all():
                    raise ValueError(f"Non-finite boxes at {path}")
                measured = processed >= args.warmup
                processed += 1
                if measured:
                    sequence_time += elapsed
                    sequence_timed += 1
                writer.writerow([video.name, index + 1, f"{elapsed:.9f}", int(measured),
                                 len(result), *frames.tensors.shape[-2:]])
            file.flush()
            seconds += sequence_time
            timed += sequence_timed
            manifest["sequences"][video.name] = dict(frames=len(paths), timed_frames=sequence_timed, seconds=sequence_time)
            print(f"{video.name}  {sequence_timed} timed frames", flush=True)
    if timed == 0:
        raise ValueError("No measured frames remain after warmup.")
    manifest.update(processed_frames=processed, timed_frames=timed, timed_seconds=seconds, fps=timed / seconds)
    (args.output / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{timed} frames | {1000 * seconds / timed:.2f} ms/frame | {timed / seconds:.2f} FPS")


if __name__ == "__main__":
    main()
