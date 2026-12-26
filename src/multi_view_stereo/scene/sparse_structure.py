from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from array_type import Float64Array, IntegerArray


@dataclass(frozen=True, eq=False)
class SparseStructure:
    """
    Sparse points of structure from motion and the images that observe them.

    They choose the source views of each image and bound its depths.

    Parameters
    ----------
    points : Float64Array
        World points with shape (P, 3).
    image_indices : IntegerArray
        Image of each observation, (O,).
    point_indices : IntegerArray
        Point of each observation, (O,).

    Raises
    ------
    ValueError
        If the points are not finite (P, 3), the observation arrays differ in
        shape, or a point index lies outside [0, P) or an image index is negative.
    """

    points: Float64Array
    image_indices: IntegerArray
    point_indices: IntegerArray

    def __post_init__(self) -> None:
        """Validate the arrays and store read-only copies."""
        points = np.array(self.points, dtype=np.float64, copy=True)
        if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
            raise ValueError(
                f"Invalid points: must be finite with shape (P, 3), got {points.shape}."
            )
        image_indices = np.array(self.image_indices, dtype=np.int64, copy=True)
        point_indices = np.array(self.point_indices, dtype=np.int64, copy=True)
        if image_indices.ndim != 1 or image_indices.shape != point_indices.shape:
            raise ValueError(
                "Invalid observations: image and point indices must be 1-D of one "
                + f"length, got {image_indices.shape} and {point_indices.shape}."
            )
        if point_indices.size and (
            point_indices.min() < 0 or point_indices.max() >= len(points)
        ):
            raise ValueError(f"Invalid point indices: must lie in [0, {len(points)}).")
        if image_indices.size and image_indices.min() < 0:
            raise ValueError("Invalid image indices: must not be negative.")
        for array in (points, image_indices, point_indices):
            array.setflags(write=False)
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "image_indices", image_indices)
        object.__setattr__(self, "point_indices", point_indices)

    @cached_property
    def distinct_observations(self) -> tuple[IntegerArray, IntegerArray]:
        """
        Return the image and point of every distinct observation, by image then point.

        Returns
        -------
        tuple[IntegerArray, IntegerArray]
            Image indices and point indices, each (O,), read-only.
        """
        keys = np.unique(self.image_indices * len(self.points) + self.point_indices)
        images = keys // max(len(self.points), 1)
        points = keys - images * len(self.points)
        images.setflags(write=False)
        points.setflags(write=False)
        return images, points

    def observed_points(self, image: int) -> IntegerArray:
        """
        Return the distinct points that ``image`` observes, ascending.

        Parameters
        ----------
        image : int
            Image index.
        """
        images, points = self.distinct_observations
        bounds = np.searchsorted(images, [image, image + 1])
        return points[bounds.item(0) : bounds.item(1)]
