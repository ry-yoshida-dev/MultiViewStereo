from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float32Array


@dataclass(frozen=True, eq=False)
class DepthMap:
    """
    A depth, a normal, and a matching cost per pixel of one view.

    Depths are along the optical axis of the view's pinhole camera; normals
    are unit vectors in its camera frame, facing the camera.

    Parameters
    ----------
    depth : Float32Array
        Depth of each pixel with shape (H, W); zero where none was estimated.
    normal : Float32Array
        Normal of each pixel with shape (H, W, 3).
    cost : Float32Array
        Aggregated matching cost of each pixel, (H, W); lower is better. The
        photometric part lies in [0, 2], and the geometric stage adds up to
        ``geometric_weight * geometric_max_error``.

    Raises
    ------
    ValueError
        If the shapes disagree or a depth is negative or not finite.
    """

    depth: Float32Array
    normal: Float32Array
    cost: Float32Array

    def __post_init__(self) -> None:
        """Validate the shapes and store read-only copies."""
        depth = np.array(self.depth, dtype=np.float32, copy=True)
        normal = np.array(self.normal, dtype=np.float32, copy=True)
        cost = np.array(self.cost, dtype=np.float32, copy=True)
        if (
            depth.ndim != 2
            or normal.shape != (*depth.shape, 3)
            or cost.shape != depth.shape
        ):
            raise ValueError(
                "Invalid depth map: depth (H, W), normal (H, W, 3), and cost (H, W) must "
                + f"agree, got {depth.shape}, {normal.shape}, {cost.shape}."
            )
        if not np.all(np.isfinite(depth)) or np.any(depth < 0.0):
            raise ValueError(
                "Invalid depth map: depths must be finite and not negative."
            )
        for array in (depth, normal, cost):
            array.setflags(write=False)
        object.__setattr__(self, "depth", depth)
        object.__setattr__(self, "normal", normal)
        object.__setattr__(self, "cost", cost)

    @property
    def is_valid(self) -> BoolArray:
        """Return whether each pixel has a depth, (H, W)."""
        return self.depth > 0.0

    def filtered(self, max_cost: float) -> DepthMap:
        """
        Return the map without the depths that cost more than ``max_cost``.

        Parameters
        ----------
        max_cost : float
            Largest kept cost.
        """
        is_kept = self.cost <= max_cost
        return DepthMap(
            depth=np.where(is_kept, self.depth, 0.0),
            normal=self.normal,
            cost=self.cost,
        )
