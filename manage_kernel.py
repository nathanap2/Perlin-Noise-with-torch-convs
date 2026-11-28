import numpy as np
import torch
from smoothstep_functions import fade

"""
Core code for the torch ConvTranspose2d method.
It is mathematically equivalent to the classical Perlin algorithm,
expressed as a transposed convolution on a 2-channel gradient grid.
"""


def build_centered_smoothstep_kernel(cell_size: int, smoothstep_fn=fade) -> np.ndarray:
    """Build 2D smoothstep window of shape (2*cell_size+1, 2*cell_size+1)."""
    axis = np.arange(-cell_size, cell_size + 1, dtype=np.float64)
    t = 1.0 - np.abs(axis) / cell_size
    try:
        val = np.asarray(smoothstep_fn(t), dtype=np.float64)
        if val.shape != t.shape:
            raise TypeError
    except (TypeError, ValueError):
        val = np.array([smoothstep_fn(float(x)) for x in t], dtype=np.float64)
    return np.outer(val, val).astype(np.float32)


def build_offset_field(cell_size: int) -> np.ndarray:
    """Build 2D offset field of shape (2, 2*cell_size+1, 2*cell_size+1) in (row, col) order."""
    axis = (np.arange(-cell_size, cell_size + 1, dtype=np.float64) / cell_size).astype(np.float32)
    dr, dc = np.meshgrid(axis, axis, indexing="ij")
    return np.stack((dr, dc), axis=0)


def build_perlin_kernel(cell_size: int) -> np.ndarray:
    dxdy = build_offset_field(cell_size)  # (Δrow, Δcol), shape=(2, H, W)
    fade_map = build_centered_smoothstep_kernel(cell_size)  # shape=(H, W)
    kernel = dxdy * fade_map
    return kernel[None, ...]


def build_perlin_transpose_conv(cell_size: int) -> torch.nn.ConvTranspose2d:
    kernel_size = 2 * cell_size + 1
    convT = torch.nn.ConvTranspose2d(
        in_channels=2,
        out_channels=1,
        kernel_size=kernel_size,
        stride=cell_size,
        padding=cell_size,
        bias=False,
    )
    kernel = torch.from_numpy(build_perlin_kernel(cell_size)).permute(1, 0, 2, 3)
    with torch.no_grad():
        convT.weight.copy_(kernel)
    return convT
