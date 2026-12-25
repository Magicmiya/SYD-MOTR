# SYD-MOTR - Online inference and submission export
# SPDX-FileCopyrightText: 2026 MiyaLiu
# SPDX-License-Identifier: LicenseRef-MITNC-1.1

"""Online tracking and submission export for SYD-MOTR."""

import json
from pathlib import Path
import zipfile

import torch
import yaml
from tqdm import tqdm

from data.frames import DATASETS, evaluation_transform, frame_paths, read_image, sequences
from module import build_module, load_checkpoint, tensor_list_to_ntensor
from .evaluator import evaluate, has_complete_gt
from .mot_results import write_results


ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg["dataset"] not in DATASETS:
        raise ValueError(f"Unknown dataset {cfg['dataset']}")
    return cfg


def load_tracker(cfg, checkpoint, device):
    path = checkpoint or ROOT / cfg["checkpoint"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See the checkpoint table in README.md.")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device cpu for a small diagnostic run.")
        try:
            import MultiScaleDeformableAttention
        except ImportError as error:
            raise RuntimeError("Build the CUDA extension as described in README.md.") from error
    model = load_checkpoint(build_module(cfg), path).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"{cfg['dataset']} | {params:,} parameters")
    return model


def export_tracks(tracks, settings):
    return tracks[0].result(
        only_active=settings["result_only_active"],
        min_score=settings["result_score_thresh"],
        min_area=settings["result_min_area"],
    )


def track_video(model, video, settings, device):
    transform = evaluation_transform(settings)
    results = []
    for index, path in enumerate(tqdm(frame_paths(video), desc=video.name, leave=False)):
        image, (width, height) = read_image(path, transform)
        if index == 0:
            tracks = model.start_sequence(width, height)
        frames = tensor_list_to_ntensor(image.unsqueeze(0).to(device))
        tracks = model(frames, tracks)
        results.append(export_tracks(tracks, settings))
    return results


def build_submission_zip(result_dir, zip_path):
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(result_dir.glob("*.txt")):
            archive.write(path, arcname=path.name)


@torch.no_grad()
def inference_offline(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = load_config(args.config)
    name = cfg["dataset"]
    if args.check_only:
        load_tracker(cfg, args.checkpoint, "cpu")
        return

    videos = sequences(args.data_root / DATASETS[name] / args.split, args.sequences)
    labeled = has_complete_gt(videos)
    if (args.split == "val" or name == "BFT") and not labeled:
        raise FileNotFoundError("Local evaluation requires gt/gt.txt for each selected sequence.")
    output = args.output or Path("outputs") / name / args.split
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new directory with --output.")
    model = load_tracker(cfg, args.checkpoint, args.device)
    results = output / "result"
    results.mkdir(parents=True)
    counts = {}
    for video in videos:
        predictions = track_video(model, video, cfg["Inference"], args.device)
        write_results(str(results / (video.name + ".txt")), predictions, dataset_name=name)
        counts[video.name] = len(predictions)
        print(f"{video.name}  {len(predictions)} frames")

    report = dict(config=cfg, split=args.split, device=args.device,
                  torch_version=str(torch.__version__), frames=counts, total_frames=sum(counts.values()))
    if args.split == "test" and not args.sequences:
        archive = output / "submission.zip"
        build_submission_zip(results, archive)
        print(f"Submission saved to {archive}")
    if labeled:
        scores = evaluate(videos, results, output / "metrics")
        report["scores"] = scores
        print("  ".join(f"{key} {value:.3f}" for key, value in scores.items()))
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Results saved to {output}")
