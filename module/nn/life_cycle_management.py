# Modified for SYD-MOTR - Track lifecycle and memory updates
# Copyright (c) 2026 MiyaLiu (SYD-MOTR changes only, LicenseRef-MITNC-1.1).
# Modified from MeMOTR (https://github.com/MCG-NJU/MeMOTR)

from typing import Any, Dict, List

import torch
import torch.nn as nn

from .instance import TrackInstances as Track, TrackState


class LifeCycleManagement(nn.Module):
    def __init__(self, new_born_threshold, track_thresh, miss_tolerance, sudden_death_threshold,
                 memory_capacity, runtime_memory_len):
        super().__init__()
        self.new_born_threshold = new_born_threshold
        self.track_thresh = track_thresh
        self.miss_tolerance = miss_tolerance
        self.sudden_death_threshold = sudden_death_threshold
        self.memory_capacity = memory_capacity
        self.runtime_memory_len = runtime_memory_len
        self.frame_idx = 0
        self.max_obj_id = 1

    def forward(
        self,
        tracks: List[Track],
        decoder_out: Dict[str, Any],
    ) -> List[Track]:
        main_out = decoder_out["data"]["main_outputs"]
        n_det = decoder_out["meta"]["query_nums"]["det"]
        current_frame = self.frame_idx + 1
        pred_logits_all = main_out["logits"][-1]
        pred_bboxes_all = main_out["bbox"][-1]
        pred_memory_all = main_out["memory_token"][-1]
        pred_memory_record_ids_all = main_out["memory_record_ids"][-1]
        lifecycle_logits_all = pred_logits_all.detach()
        lifecycle_bboxes_all = pred_bboxes_all.detach()
        pred_scores_all, pred_labels_all = lifecycle_logits_all.sigmoid().max(dim=-1)

        # 1. Refresh observations/memories and commit lifecycle states.
        surviving_tracks: List[Track] = []
        pred_mask_all = main_out.get("mask", None)
        for b, track in enumerate(tracks):
            track.frame = current_frame
            if len(track) == 0:
                surviving_tracks.append(track)
                continue

            prev_states = track.states.clone()
            track_slice = slice(n_det, n_det + len(track))
            current_boxes = lifecycle_bboxes_all[b, track_slice, :]
            current_logits = lifecycle_logits_all[b, track_slice, :]
            current_memory = pred_memory_all[b, track_slice, :]
            current_memory_record_ids = pred_memory_record_ids_all[b, track_slice]
            scores = pred_scores_all[b, track_slice]
            new_labels = pred_labels_all[b, track_slice]
            track.boxes = current_boxes
            track.logits = current_logits

            label_changed = track.labels != new_labels
            track.labels = new_labels
            transient_mask = (prev_states == int(TrackState.NOISE)) | (prev_states == int(TrackState.FAKE))
            managed_mask = ~transient_mask
            reliable_mask = managed_mask & (scores >= self.track_thresh) & (~label_changed)

            sudden_death_mask = (
                managed_mask
                & (prev_states == int(TrackState.NEW))
                & (~reliable_mask)
                & (scores < self.sudden_death_threshold)
            )

            miss_mask = managed_mask & (~reliable_mask) & (~sudden_death_mask)
            track.miss_count[miss_mask] += 1
            track.miss_count[reliable_mask] = 0

            dead_mask = miss_mask & (track.miss_count >= self.miss_tolerance)
            lost_mask = miss_mask & (~dead_mask)
            track.states[reliable_mask] = int(TrackState.RELIABLE)
            track.states[lost_mask] = int(TrackState.LOST)
            track.states[dead_mask] = int(TrackState.DEAD)

            # State is the sole recurrent-write authority; LOST and removed tracks never write.
            self._write_memory(
                track=track,
                write_mask=managed_mask & (track.states == int(TrackState.RELIABLE)),
                memory_token=current_memory,
                boxes=current_boxes,
                scores=scores,
                frame_idx=current_frame,
                record_ids=current_memory_record_ids,
            )

            keep = managed_mask & (~sudden_death_mask) & (~dead_mask)
            keep_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)

            # Reuse the current instance when no target exits the propagated track set.
            surviving_tracks.append(track if keep_idx.numel() == len(track) else track[keep_idx])

        # 2. Select newborn detections.
        det_logits = pred_logits_all[:, :n_det, :]
        if pred_mask_all is None:
            det_mask = torch.zeros(det_logits.shape[:2], dtype=torch.bool, device=det_logits.device)
        else:
            det_mask = pred_mask_all[-1, :, :n_det]
        det_scores = pred_scores_all[:, :n_det]
        candidate_threshold = self.new_born_threshold
        high_conf_index = [
            torch.nonzero((scores >= candidate_threshold) & (~mask), as_tuple=False).squeeze(-1)
            for scores, mask in zip(det_scores, det_mask)
        ]

        # 3. Assign new identities.
        pred_logits = lifecycle_logits_all
        pred_bboxes = lifecycle_bboxes_all
        pred_memory = pred_memory_all
        pred_scores = pred_scores_all
        candidate_tracks: List[Track | None] = []
        for b, track in enumerate(tracks):
            idx = high_conf_index[b].to(device=track.device, dtype=torch.long)
            num_candidates = int(idx.numel())
            ids = torch.arange(
                self.max_obj_id,
                self.max_obj_id + num_candidates,
                dtype=torch.long,
                device=track.device,
            )
            self.max_obj_id += num_candidates
            states = torch.full((num_candidates,), int(TrackState.NEW), dtype=torch.long, device=track.device)

            if num_candidates == 0:
                candidate_tracks.append(None)
                continue

            scores = pred_scores[b, idx]
            candidate_track = Track.as_like(
                track,
                memory_len=track.memory_len,
                **{
                    "ids": ids,
                    "boxes": pred_bboxes[b, idx, :],
                    "logits": pred_logits[b, idx, :],
                    "labels": pred_labels_all[b, idx],
                    "miss_count": torch.zeros(num_candidates, dtype=torch.long, device=track.device),
                    "states": states,
                },
            )
            self._write_memory(
                track=candidate_track,
                # Every selected detection candidate needs one real memory seed for the next round.
                write_mask=torch.ones((num_candidates,), dtype=torch.bool, device=track.device),
                memory_token=pred_memory[b, idx, :],
                boxes=pred_bboxes[b, idx, :],
                scores=scores,
                frame_idx=current_frame,
                record_ids=pred_memory_record_ids_all[b, idx],
            )
            candidate_tracks.append(candidate_track)

        # 4. Merge every track that will propagate.
        next_tracks: List[Track] = []
        for previous_track, candidate_track in zip(surviving_tracks, candidate_tracks):
            if candidate_track is None:
                active_tracks = previous_track
            elif len(previous_track) == 0:
                active_tracks = candidate_track
            else:
                active_tracks = Track.cat(previous_track, candidate_track)

            next_tracks.append(active_tracks)

        self.frame_idx = current_frame
        return next_tracks

    def init_a_clip(self, batch: Dict[str, Any], device: torch.device):
        del batch, device
        self.frame_idx = 0
        self.max_obj_id = 1

    def _write_memory(
        self,
        track: Track,
        write_mask: torch.Tensor,
        memory_token: torch.Tensor,
        boxes: torch.Tensor,
        scores: torch.Tensor,
        frame_idx: int,
        record_ids: torch.Tensor,
    ) -> None:
        """Append reliable observations to the per-track FIFO buffer."""
        if len(track) == 0:
            return
        if track.memory_len > self.memory_capacity:
            raise ValueError(
                f"Track memory length {track.memory_len} exceeds LCM capacity {self.memory_capacity}"
            )
        fifo_len = track.memory_len

        write_mask = write_mask.to(device=track.device, dtype=torch.bool)
        if write_mask.shape != (len(track),):
            raise ValueError(f"write_mask must have shape {(len(track),)}, got {tuple(write_mask.shape)}")

        slots = track.memory_write_ptr.clamp(min=0, max=fifo_len - 1)
        token = memory_token.detach()
        token = token.to(device=track.device, dtype=track.memory_tokens.dtype)
        token_slots = slots[:, None, None].expand(-1, 1, track.hidden_dim)
        token_candidate = track.memory_tokens.scatter(1, token_slots, token[:, None, :])
        write_3d = write_mask[:, None, None]
        track.memory_tokens = torch.where(write_3d, token_candidate, track.memory_tokens)

        box = boxes.detach().to(device=track.device, dtype=torch.float32)
        box_slots = slots[:, None, None].expand(-1, 1, 4)
        box_candidate = track.memory_boxes.scatter(1, box_slots, box[:, None, :])
        track.memory_boxes = torch.where(write_3d, box_candidate, track.memory_boxes)

        write_2d = write_mask[:, None]
        frame = torch.full((len(track), 1), int(frame_idx), dtype=torch.long, device=track.device)
        frame_candidate = track.memory_frame_idx.scatter(1, slots[:, None], frame)
        track.memory_frame_idx = torch.where(write_2d, frame_candidate, track.memory_frame_idx)

        record_ids = record_ids.detach().to(device=track.device, dtype=torch.long)[:, None]
        record_candidate = track.memory_record_ids.scatter(1, slots[:, None], record_ids)
        track.memory_record_ids = torch.where(write_2d, record_candidate, track.memory_record_ids)

        score = scores.detach().to(device=track.device, dtype=torch.float32)[:, None]
        score_candidate = track.memory_scores.scatter(1, slots[:, None], score)
        track.memory_scores = torch.where(write_2d, score_candidate, track.memory_scores)
        track.memory_write_ptr = torch.where(write_mask, (slots + 1) % fifo_len, track.memory_write_ptr)
        track.memory_valid_cnt = torch.where(
            write_mask,
            torch.clamp(track.memory_valid_cnt + 1, max=fifo_len),
            track.memory_valid_cnt,
        )
