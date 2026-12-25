# SYD-MOTR - MOT result export
# Adapted from TAQ-MOTR (MIT), script/inference.py

"""MOT-format output."""
import os

import numpy as np


def _get_submission_coordinate_offset(dataset_name: str) -> tuple[float, float]:
    dataset_key = str(dataset_name or "").strip().lower()
    if dataset_key == "sportsmot":
        # SportsMOT submission follows 1-based top-left coordinates, so only left/top shift by +1.
        return 1.0, 1.0
    return 0.0, 0.0


def write_results(filename, results, dataset_name: str = ""):
    if isinstance(results, list):
        if len(results) == 0:
            results = np.empty((0, 9), dtype=np.float32)
        else:
            results = np.concatenate(results, axis=0)
    elif isinstance(results, np.ndarray):
        pass
    else:
        raise TypeError(f"Unsupported results type: {type(results)}")
    save_format = "{frame},{id},{x1:.3f},{y1:.3f},{w:.2f},{h:.2f},{s:.2f},-1,-1,-1\n"
    x_offset, y_offset = _get_submission_coordinate_offset(dataset_name=dataset_name)
    temp_filename = filename + ".tmp"
    os.makedirs(os.path.dirname(temp_filename), exist_ok=True)
    with open(temp_filename, "w", encoding="utf-8") as f:
        for i in range(len(results)):
            frame, t_id, x1, y1, w, h, s, label, vis = results[i]
            line = save_format.format(
                frame=int(frame),
                id=int(t_id),
                x1=round(float(x1) + x_offset, 2),
                y1=round(float(y1) + y_offset, 2),
                w=round(w, 2),
                h=round(h, 2),
                s=round(s, 2),
            )
            f.write(line)
    os.replace(temp_filename, filename)
