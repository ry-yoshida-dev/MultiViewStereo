from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array

from ..scene import SparseStructure
from ..undistortion import PinholeView


@dataclass(frozen=True)
class DepthRangeEstimator:
    """
    Bound the depths of each view by the sparse points it observes.

    As COLMAP's undistorter does, the range spans the given percentiles of
    the depths of the observed points in front of the camera, widened by a
    margin on either side.

    Parameters
    ----------
    lower_percentile : float, default 1.0
        Percentile of the depths that sets the nearest depth, before the margin.
    upper_percentile : float, default 99.0
        Percentile that sets the farthest depth.
    margin : float, default 0.25
        Fraction by which the nearest depth shrinks and the farthest grows.
    minimum_point_count : int, default 3
        Fewest observed points in front of a camera to bound its depths.

    Raises
    ------
    ValueError
        If the percentiles are not ordered within [0, 100], the margin is not
        in [0, 1), or the point count is not positive.
    """

    lower_percentile: float = 1.0
    upper_percentile: float = 99.0
    margin: float = 0.25
    minimum_point_count: int = 3

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not 0.0 <= self.lower_percentile < self.upper_percentile <= 100.0:
            raise ValueError(
                "Invalid percentiles: must satisfy 0 <= lower < upper <= 100, got "
                + f"{self.lower_percentile} and {self.upper_percentile}."
            )
        if not 0.0 <= self.margin < 1.0:
            raise ValueError(f"Invalid margin: must lie in [0, 1), got {self.margin}.")
        if self.minimum_point_count < 1:
            raise ValueError(
                f"Invalid minimum point count: must be positive, got {self.minimum_point_count}."
            )

    def estimate(
        self, views: Sequence[PinholeView], sparse: SparseStructure
    ) -> Float64Array:
        """
        Return the nearest and farthest depth of each view, (N, 2).

        A view that observes fewer than ``minimum_point_count`` points in front
        of it, or whose points all lie at one depth without a margin, gets NaN
        for both: it has no depth range, and no depth map is estimated for it.

        Parameters
        ----------
        views : Sequence[PinholeView]
            The N views.
        sparse : SparseStructure
            Sparse points and their observations.
        """
        ranges = np.empty((len(views), 2))
        for index, view in enumerate(views):
            points = sparse.points[sparse.observed_points(index)]
            depths = (points @ view.rotation[2:3].T).ravel() + view.translation.item(2)
            depths = depths[depths > 0.0]
            if len(depths) < self.minimum_point_count:
                ranges[index] = np.nan
                continue
            bounds = np.percentile(
                depths, [self.lower_percentile, self.upper_percentile]
            )
            near = bounds.item(0) * (1.0 - self.margin)
            far = bounds.item(1) * (1.0 + self.margin)
            ranges[index] = (near, far) if near < far else (np.nan, np.nan)
        return ranges
