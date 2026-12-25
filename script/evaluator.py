# SYD-MOTR - Local evaluation with TrackEval
# SPDX-FileCopyrightText: 2026 MiyaLiu
# SPDX-License-Identifier: LicenseRef-MITNC-1.1

"""TrackEval for labeled splits, with the same single-class protocol on all datasets."""

from pathlib import Path

import trackeval


def has_complete_gt(videos):
    labeled = [(v / "gt" / "gt.txt").is_file() for v in videos]
    if any(labeled) and not all(labeled):
        missing = [v.name for v, ok in zip(videos, labeled) if not ok]
        raise ValueError(f"Partial ground truth. Missing gt/gt.txt for {missing}")
    return all(labeled)


def evaluate(videos, result_dir: Path, output_dir: Path):
    """Read only per-sequence predictions. Write metrics outside the submission directory."""
    split_dir = videos[0].parent
    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config.update(
        USE_PARALLEL=False, PRINT_CONFIG=False, PRINT_RESULTS=True, PRINT_ONLY_COMBINED=True,
        TIME_PROGRESS=False, OUTPUT_SUMMARY=True, OUTPUT_DETAILED=True, PLOT_CURVES=False,
        LOG_ON_ERROR=None,
    )
    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update(
        GT_FOLDER=str(split_dir), TRACKERS_FOLDER=str(result_dir.parent),
        TRACKERS_TO_EVAL=[result_dir.name], TRACKER_SUB_FOLDER="",
        OUTPUT_FOLDER=str(output_dir), OUTPUT_SUB_FOLDER="",
        SEQ_INFO={v.name: None for v in videos}, SEQMAP_FILE=None,
        SKIP_SPLIT_FOL=True, SPLIT_TO_EVAL=split_dir.name, BENCHMARK="MOT17", PRINT_CONFIG=False,
    )
    metrics_config = {"METRICS": ["HOTA", "CLEAR", "Identity"], "THRESHOLD": 0.5, "PRINT_CONFIG": False}
    metrics = [m(metrics_config) for m in (trackeval.metrics.HOTA, trackeval.metrics.CLEAR, trackeval.metrics.Identity)]
    dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
    results, _ = trackeval.Evaluator(eval_config).evaluate([dataset], metrics)
    overall = results[dataset.get_name()][result_dir.name]["COMBINED_SEQ"]["pedestrian"]
    return {
        "HOTA": float(overall["HOTA"]["HOTA"].mean() * 100),
        "AssA": float(overall["HOTA"]["AssA"].mean() * 100),
        "IDF1": float(overall["Identity"]["IDF1"] * 100),
        "DetA": float(overall["HOTA"]["DetA"].mean() * 100),
    }
