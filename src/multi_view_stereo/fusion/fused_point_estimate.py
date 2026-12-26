from __future__ import annotations

from enum import Enum


class FusedPointEstimate(Enum):
    """
    How the agreeing pixels of a fused point make its position and color.

    Normals are always averaged and normalized.

    Attributes
    ----------
    MEDIAN : FusedPointEstimate
        The per-coordinate median of the positions and colors, as COLMAP
        fuses them: one pixel that passes the checks with an outlying depth
        or color does not move the point. The default.
    MEAN : FusedPointEstimate
        The mean, which averages the noise of the depths best when they all
        agree.
    """

    MEDIAN = "median"
    MEAN = "mean"
