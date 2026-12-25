# Modified for SYD-MOTR - Track state and history
# Copyright (c) 2026 MiyaLiu (SYD-MOTR changes only, LicenseRef-MITNC-1.1).
# Copyright (c) Ruopeng Gao. All Rights Reserved.
# Modified from MeMOTR (https://github.com/MCG-NJU/MeMOTR)
import torch
import numpy as np
from typing import Optional
from .base_instances_V2 import BaseInstances
from ..common import box_cxcywh_to_xyxy


class TrackInstances(BaseInstances):
    """
    Tracked Instances.
    """

    def __init__(
            self, frame_height: float, frame_width: float, hidden_dim: int = 256, num_classes: int = 1,
            frame=0, device=torch.device("cpu"), memory_len: int = 16,
            longterm_memory_len: int = 4, **kwargs
    ):
        super().__init__(
            frame_height,
            frame_width,
            hidden_dim,
            num_classes,
            frame,
            device,
            memory_len=memory_len,
            longterm_memory_len=longterm_memory_len,
            **kwargs,
        )

    def __repr__(self):
        return f"frame{self.frame:0>{4}}-{self._len}-{self.ids.tolist()}"

    def result(self, only_active: bool = False, min_score: Optional[float] = None, min_area: Optional[float] = None,
               frame_width: Optional[float] = None, frame_height: Optional[float] = None, ) -> np.ndarray:
        """Export current tracks in MOTChallenge txt format order.

        Args:
            frame_height (int):
            frame_width (int):
            only_active: If True, only export active tracks (not disappeared in current frame).
            min_score: Minimum score threshold for exporting.
            min_area: Minimum bbox area threshold in pixel space (w*h) after scaling.
        """
        if self._len == 0:
            return np.empty((0, 9), dtype=np.float32)

        states = self.states if self.states is not None else torch.full((self._len,), 4, dtype=torch.long, device=self.device)
        # Visible states: NEW/RELIABLE/RECOVER/CONFUSED/LOST.
        valid_mask = states < 5
        if only_active:
            # Active states: NEW/RELIABLE/RECOVER/CONFUSED.
            valid_mask = valid_mask & (states <= 3)
        if not valid_mask.any():
            return np.empty((0, 9), dtype=np.float32)

        boxes = self.boxes[valid_mask]
        ids = self.ids[valid_mask]
        scores = self.scores[valid_mask]
        labels = self.labels[valid_mask]

        boxes_xyxy = box_cxcywh_to_xyxy(boxes)
        fw = float(self.frame_width) if frame_width is None else float(frame_width)
        fh = float(self.frame_height) if frame_height is None else float(frame_height)
        scale = torch.as_tensor(
            [fw, fh, fw, fh],
            dtype=boxes_xyxy.dtype,
            device=self.device
        )
        boxes_xyxy = boxes_xyxy * scale
        boxes_xywh = torch.cat([boxes_xyxy[:, :2], boxes_xyxy[:, 2:] - boxes_xyxy[:, :2]], dim=1)

        if min_score is not None:
            keep = scores >= float(min_score)
            if not keep.any():
                return np.empty((0, 9), dtype=np.float32)
            boxes_xywh = boxes_xywh[keep]
            ids = ids[keep]
            scores = scores[keep]
            labels = labels[keep]

        if min_area is not None and float(min_area) > 0:
            area = boxes_xywh[:, 2] * boxes_xywh[:, 3]
            keep = area >= float(min_area)
            if not keep.any():
                return np.empty((0, 9), dtype=np.float32)
            boxes_xywh = boxes_xywh[keep]
            ids = ids[keep]
            scores = scores[keep]
            labels = labels[keep]

        frame_col = torch.full((len(ids), 1), self.frame, dtype=torch.long, device=self.device)
        visibility_col = torch.ones((len(ids), 1), dtype=torch.long, device=self.device)

        result_cols = [
            frame_col,
            ids.unsqueeze(1),
            boxes_xywh,
            scores.unsqueeze(1),
            labels.unsqueeze(1),
            visibility_col
        ]
        result = torch.cat(result_cols, dim=1).detach().to('cpu').numpy().astype(np.float32, copy=False)
        return result
