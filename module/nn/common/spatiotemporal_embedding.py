# SYD-MOTR - Spatiotemporal embeddings
# Adapted from TAQ-MOTR (MIT), module/nn/common/spatiotemporal_embedding.py
# Copyright (c) 2026 MiyaLiu (SYD-MOTR changes only, LicenseRef-MITNC-1.1).

import math

import torch
import torch.nn as nn

from .nested_tensor import NestedTensor


def coords_from_mask(
    mask: torch.Tensor,
    normalize: bool = True,
    scale: float = 2 * math.pi,
    eps: float = 1e-6,
    flatten: bool = False,
) -> torch.Tensor:
    """
    Build XY coordinates from padding mask.

    Args:
        mask: [B, H, W], True means padding.
        normalize: normalize coordinates to [0, scale] by valid region.
        scale: coordinate scale used for sine encoding.
        flatten: return [B, H*W, 2] when True, else [B, H, W, 2].
    """
    if mask.ndim != 3:
        raise ValueError(f"mask must be [B, H, W], got {tuple(mask.shape)}")

    not_mask = ~mask
    y = not_mask.cumsum(dim=1, dtype=torch.float32)
    x = not_mask.cumsum(dim=2, dtype=torch.float32)
    if normalize:
        y = (y - 0.5) / (y[:, -1:, :] + eps) * scale
        x = (x - 0.5) / (x[:, :, -1:] + eps) * scale
    coords = torch.stack([x, y], dim=-1)
    if flatten:
        coords = coords.flatten(1, 2)
    return coords


def coords_from_hw(
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    scale: float = 1.0,
    flatten: bool = True,
    w_first: bool = False,
) -> torch.Tensor:
    """
    Build XY mesh-grid coordinates.

    Args:
        w_first:
            - False: standard [H, W] layout.
            - True: legacy [W, H] flatten order (for compatibility).
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"height/width must be > 0, got {(height, width)}")

    if w_first:
        grid_w = torch.arange(width, dtype=dtype, device=device)
        grid_h = torch.arange(height, dtype=dtype, device=device)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing="ij")
        coords = torch.stack([grid_w, grid_h], dim=-1).unsqueeze(0) * scale
    else:
        grid_y = torch.arange(height, dtype=dtype, device=device)
        grid_x = torch.arange(width, dtype=dtype, device=device)
        grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
        coords = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0) * scale

    if flatten:
        coords = coords.flatten(1, 2)
    return coords


def sine_position_embedding(
    pos: torch.Tensor,
    hidden_dim: int,
    temperature: float = 10000.0,
    scale: float = 2 * math.pi,
    axis_order: str | None = None,
    feature_order: str = "interleaved",
) -> torch.Tensor:
    """Encode normalized points or boxes with one public sine-cosine interface."""
    coord_dim = int(pos.shape[-1])
    if coord_dim <= 0 or hidden_dim % coord_dim != 0:
        raise ValueError(f"hidden_dim={hidden_dim} must be divisible by coordinate dim={coord_dim}")
    per_coord_dim = hidden_dim // coord_dim
    if per_coord_dim % 2 != 0:
        raise ValueError(f"per-coordinate feature dim must be even, got {per_coord_dim}")

    if axis_order is not None:
        if coord_dim != 2 or axis_order not in {"xy", "yx"}:
            raise ValueError(f"axis_order requires 2D coordinates and must be 'xy' or 'yx', got {axis_order}")
        if axis_order == "yx":
            pos = pos[..., [1, 0]]

    dim_i = torch.arange(per_coord_dim, dtype=torch.float32, device=pos.device)
    dim_i = temperature ** (2 * torch.div(dim_i, 2, rounding_mode="trunc") / per_coord_dim)
    phase = pos.to(dtype=torch.float32)[..., None] * float(scale) / dim_i
    sin = phase[..., 0::2].sin()
    cos = phase[..., 1::2].cos()
    if feature_order == "interleaved":
        encoded = torch.stack((sin, cos), dim=-1).flatten(-2)
    elif feature_order == "grouped":
        encoded = torch.cat((sin, cos), dim=-1)
    else:
        raise ValueError(f"feature_order must be 'interleaved' or 'grouped', got {feature_order}")
    return encoded.flatten(-2)


class PositionEmbeddingSine(nn.Module):
    """Build a 2D image-grid sine embedding from a NestedTensor padding mask."""

    def __init__(
        self,
        hidden_dim: int = 256,
        temperature: float = 10000.0,
        normalize: bool = False,
        scale: float | None = None,
    ):
        super().__init__()
        if normalize and scale is None:
            raise ValueError("scale is required when normalize=True")
        if scale is not None and not normalize:
            raise ValueError("normalize must be True when scale is provided")
        self.hidden_dim = hidden_dim
        self.temperature = temperature
        self.normalize = normalize
        self.scale = 1.0 if scale is None else float(scale)

    def forward(self, ntensor: NestedTensor) -> torch.Tensor:
        _, mask = ntensor.decompose()
        if mask is None:
            raise ValueError("PositionEmbeddingSine requires a padding mask")
        coords = coords_from_mask(mask=mask, normalize=self.normalize, scale=1.0, flatten=False)
        pos = sine_position_embedding(
            pos=coords,
            hidden_dim=self.hidden_dim,
            temperature=self.temperature,
            scale=self.scale,
            axis_order="yx",
        )
        return pos.permute(0, 3, 1, 2)


def build_position_embedding(config: dict) -> PositionEmbeddingSine:
    return PositionEmbeddingSine(
        hidden_dim=int(config["HIDDEN_DIM"]),
        normalize=True,
        scale=2 * math.pi,
        temperature=20,
    )


class RandomFourierEncoder(nn.Module):
    """
    Encode continuous inputs with random Fourier features and project to hidden_dim.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_frequencies: int = 64,
        scale: float = 1.0,
    ):
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be > 0, got {input_dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}")
        if num_frequencies <= 0:
            raise ValueError(f"num_frequencies must be > 0, got {num_frequencies}")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_frequencies = num_frequencies
        gaussian = scale * torch.randn(input_dim, num_frequencies)
        self.register_buffer("gaussian_matrix", gaussian)
        self.proj = nn.Linear(num_frequencies * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.constant_(self.proj.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.input_dim:
            raise ValueError(f"expected last dim {self.input_dim}, got {x.shape[-1]}")
        x_proj = (2.0 * math.pi) * x @ self.gaussian_matrix
        fourier = torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
        return self.norm(self.proj(fourier))


class SpatioTemporalEmbedding(nn.Module):
    """Build tracker memory positional encoding as spatial + temporal."""

    def __init__(
        self,
        hidden_dim: int,
        num_temporal_bins: int = 32,
        spatial_encoder: nn.Module | None = None,
        num_frequencies: int = 64,
        scale: float = 1.0,
        temporal_init_std: float = 0.02,
        temporal_embedding_type: str = "learned",
    ):
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}")
        if num_temporal_bins <= 0:
            raise ValueError(f"num_temporal_bins must be > 0, got {num_temporal_bins}")
        if temporal_embedding_type not in {"learned", "sinusoidal"}:
            raise ValueError(f"unsupported temporal_embedding_type: {temporal_embedding_type!r}")
        if temporal_embedding_type == "sinusoidal" and hidden_dim % 2:
            raise ValueError("sinusoidal temporal encoding requires an even hidden_dim")

        self.hidden_dim = hidden_dim
        self.num_temporal_bins = num_temporal_bins
        self.temporal_init_std = float(temporal_init_std)
        self.temporal_embedding_type = temporal_embedding_type
        self.inference_temporal_stride = 1
        self.inference_slot_count = None
        self.spatial_encoder = spatial_encoder or RandomFourierEncoder(
            input_dim=4,
            hidden_dim=hidden_dim,
            num_frequencies=num_frequencies,
            scale=scale,
        )
        self.temporal_embed = nn.Embedding(num_temporal_bins, hidden_dim)
        self.reset_parameters()

    def reset_parameters(self):
        bound = math.sqrt(3.0) * self.temporal_init_std
        nn.init.uniform_(self.temporal_embed.weight, -bound, bound)

    @torch.no_grad()
    def copy_temporal_tail(self, slot_count: int, capacity: int | None = None) -> None:
        """Initialize unused temporal rows from the last learned row."""
        capacity = self.num_temporal_bins if capacity is None else int(capacity)
        if not isinstance(slot_count, int) or isinstance(slot_count, bool) or slot_count < 1:
            raise ValueError(f"slot_count must be a positive integer, got {slot_count!r}")
        if capacity < slot_count or capacity > self.num_temporal_bins:
            raise ValueError(
                f"capacity must be in [{slot_count}, {self.num_temporal_bins}], got {capacity}"
            )
        if slot_count == capacity or self.temporal_embedding_type == "sinusoidal":
            return

        source = self.temporal_embed.weight[slot_count - 1 : slot_count]
        self.temporal_embed.weight[slot_count:capacity].copy_(source.expand(capacity - slot_count, -1))

    def encode_spatial(self, boxes: torch.Tensor) -> torch.Tensor:
        return self.spatial_encoder(boxes.to(dtype=torch.float32))

    def set_inference_temporal_reuse(self, stride: int, slot_count: int) -> None:
        """Reuse learned rows at inference without changing parameters."""
        if self.temporal_embedding_type != "learned":
            raise ValueError("Temporal reuse requires learned embeddings")
        if stride not in (1, 2) or not 1 <= slot_count <= self.num_temporal_bins:
            raise ValueError("Invalid temporal reuse stride or slot count")
        self.inference_temporal_stride = stride
        self.inference_slot_count = slot_count

    def encode_temporal(self, t_pos_idx: torch.Tensor) -> torch.Tensor:
        if self.temporal_embedding_type == "sinusoidal":
            # Raw observation age, newest=0. No window normalization or pair reuse:
            # PE(a, 2i)=sin(a/10000^(2i/d)); PE(a, 2i+1)=cos(a/10000^(2i/d)).
            age = t_pos_idx.to(dtype=torch.long).clamp_min(0)
            return sine_position_embedding(
                age.unsqueeze(-1), hidden_dim=self.hidden_dim, temperature=10000.0, scale=1.0,
            ).to(dtype=self.temporal_embed.weight.dtype)
        temporal_idx = t_pos_idx.to(dtype=torch.long).clamp(0, self.num_temporal_bins - 1)
        if self.inference_temporal_stride != 1:
            temporal_idx = (temporal_idx // self.inference_temporal_stride).clamp(max=self.inference_slot_count - 1)
        return self.temporal_embed(temporal_idx)

    def forward(
        self,
        boxes: torch.Tensor,
        t_pos_idx: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            boxes: [B, Nt, 4], normalized to [0, 1].
            t_pos_idx: [B, Nt], temporal index (0 = nearest).
            valid_mask: [B, Nt], True for valid tokens (non-padding).
        """
        if boxes.ndim != 3 or boxes.shape[-1] != 4:
            raise ValueError(f"boxes must be [B, Nt, 4], got {tuple(boxes.shape)}")
        if t_pos_idx.shape != boxes.shape[:2]:
            raise ValueError(f"t_pos_idx shape {tuple(t_pos_idx.shape)} != boxes[:2] {tuple(boxes.shape[:2])}")
        if valid_mask is not None and valid_mask.shape != boxes.shape[:2]:
            raise ValueError(f"valid_mask shape {tuple(valid_mask.shape)} != boxes[:2] {tuple(boxes.shape[:2])}")

        spatial_pos = self.encode_spatial(boxes)
        temporal_pos = self.encode_temporal(t_pos_idx.to(device=boxes.device))
        st_pos = spatial_pos + temporal_pos
        if valid_mask is not None:
            st_pos = st_pos * valid_mask.unsqueeze(-1).to(st_pos.dtype)
        return st_pos
