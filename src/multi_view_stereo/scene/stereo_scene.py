from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from camera_parameter import CameraModel
from rotation import SingleRotation

from .sparse_structure import SparseStructure
from .stereo_view import StereoView


@dataclass(frozen=True, eq=False)
class StereoScene[M: CameraModel, S: SingleRotation]:
    """
    The calibrated images of a dense reconstruction, with what bounds their depths.

    Each image needs a depth range: given in ``depth_ranges``, or taken from
    the sparse points it observes.

    Parameters
    ----------
    views : Sequence[StereoView[M, S]]
        The N images.
    sparse : SparseStructure or None, default None
        Sparse points and their observations, which choose the source views
        and bound the depths.
    depth_ranges : Float64Array or None, default None
        Nearest and farthest depth of each image with shape (N, 2), which
        override those of the sparse points.

    Raises
    ------
    ValueError
        If there are fewer than two views, their cameras differ in coordinate
        handedness, a sparse observation names an image outside the views, the depth ranges are not (N, 2) with
        ``0 < near < far < inf``, or neither sparse points nor depth ranges are
        given.
    """

    views: Sequence[StereoView[M, S]]
    sparse: SparseStructure | None = None
    depth_ranges: Float64Array | None = None

    def __post_init__(self) -> None:
        """Validate the views, the observations, and the depth ranges."""
        views = tuple(self.views)
        if len(views) < 2:
            raise ValueError(f"Invalid views: need at least two, got {len(views)}.")
        if len({view.camera.coordinate_handedness for view in views}) > 1:
            raise ValueError(
                "Invalid views: their cameras must share one coordinate handedness."
            )
        object.__setattr__(self, "views", views)
        sparse = self.sparse
        if (
            sparse is not None
            and sparse.image_indices.size
            and int(sparse.image_indices.max()) >= len(views)
        ):
            raise ValueError(
                f"Invalid sparse observations: image indices must lie in [0, {len(views)})."
            )
        if self.depth_ranges is not None:
            ranges = np.array(self.depth_ranges, dtype=np.float64, copy=True)
            if ranges.shape != (len(views), 2) or not (
                np.all(ranges[:, 0] > 0.0)
                and np.all(ranges[:, 0] < ranges[:, 1])
                and np.all(np.isfinite(ranges))
            ):
                raise ValueError(
                    "Invalid depth ranges: must have shape (N, 2) with 0 < near < far < inf."
                )
            ranges.setflags(write=False)
            object.__setattr__(self, "depth_ranges", ranges)
        elif sparse is None:
            raise ValueError(
                "Invalid scene: give sparse points or depth ranges to bound the depths."
            )

    @property
    def view_count(self) -> int:
        """Return the number of views N."""
        return len(self.views)
