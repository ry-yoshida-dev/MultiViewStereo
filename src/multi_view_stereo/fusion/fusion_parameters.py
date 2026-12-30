from __future__ import annotations

import math
from dataclasses import dataclass

from .fused_point_estimate import FusedPointEstimate


@dataclass(frozen=True)
class FusionParameters:
    """
    Checks under which depth maps agree on a point, and how they make it.

    The thresholds are COLMAP's; COLMAP asks for five agreeing pixels, three
    suit the fewer source views of a PatchMatch reference.

    Parameters
    ----------
    max_reprojection_error : float, default 2.0
        Largest distance in pixels between a reference pixel and the point of
        another view projected back into the reference, COLMAP's 2.
    max_relative_depth_error : float, default 0.01
        Largest difference between the projected depth of a point and the
        other view's depth, relative to the latter, COLMAP's 1 percent.
    max_normal_angle : float, default radians(10)
        Largest angle between the normals, COLMAP's 10 degrees; pi or more
        accepts any normals.
    minimum_view_count : int, default 3
        Fewest agreeing views of a fused point, the reference included.
    max_cost : float, default inf
        Largest matching cost of a fused depth; infinity keeps every depth.
    point_estimate : FusedPointEstimate, default FusedPointEstimate.MEDIAN
        How the agreeing pixels make the position and color of a point.

    Raises
    ------
    ValueError
        If a threshold is not positive, a threshold other than the cost is
        not finite, or the view count is below 1.
    """

    max_reprojection_error: float = 2.0
    max_relative_depth_error: float = 0.01
    max_normal_angle: float = math.radians(10.0)
    minimum_view_count: int = 3
    max_cost: float = math.inf
    point_estimate: FusedPointEstimate = FusedPointEstimate.MEDIAN

    def __post_init__(self) -> None:
        """Validate the thresholds."""
        for name, value in {
            "max_reprojection_error": self.max_reprojection_error,
            "max_relative_depth_error": self.max_relative_depth_error,
            "max_normal_angle": self.max_normal_angle,
        }.items():
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name.replace('_', ' ')}: must be positive and finite, got {value}."
                )
        if not self.max_cost > 0.0:
            raise ValueError(
                f"Invalid max cost: must be positive, got {self.max_cost}."
            )
        if self.minimum_view_count < 1:
            raise ValueError(
                f"Invalid minimum view count: must be positive, got {self.minimum_view_count}."
            )
