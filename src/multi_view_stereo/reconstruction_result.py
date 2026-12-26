from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .depth_map import DepthMap
from .fusion import PointCloud
from .undistortion import PinholeView
from .view_selection import SourceViews


@dataclass(frozen=True, eq=False)
class ReconstructionResult:
    """
    The products of dense reconstruction.

    Parameters
    ----------
    views : Sequence[PinholeView]
        The undistorted views at the matching resolution, in the order of the scene.
    source_views : SourceViews
        The source views of each view.
    depth_maps : Sequence[DepthMap]
        The final depth map of each view, at the resolution of its view.
    point_cloud : PointCloud
        The fused points.
    """

    views: Sequence[PinholeView]
    source_views: SourceViews
    depth_maps: Sequence[DepthMap]
    point_cloud: PointCloud
