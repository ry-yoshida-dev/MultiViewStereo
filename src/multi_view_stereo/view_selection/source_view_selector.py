from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray

from ..scene import SparseStructure
from ..undistortion import PinholeView
from .source_views import SourceViews


@dataclass(frozen=True)
class SourceViewSelector:
    """
    Choose the source views of every view by the triangulation angles of shared points.

    Each point seen by a reference view and a candidate adds a score that
    peaks at the triangulation angle ``best_angle`` and falls off as a Gaussian
    of width ``narrow_width`` below it and ``wide_width`` above it, the score of
    MVSNet's view selection (Yao et al., 2018), which ACMM uses: pairs whose
    shared points are many and well triangulated come first, nearly coincident
    cameras and opposite ones last. Without sparse observations, a grid of points at
    the geometric middle ``sqrt(near far)`` of each view's depth range, kept where another view sees them,
    stands in for them. Scoring takes ``sum(L^2)`` work over the track lengths
    ``L`` of the points.

    Parameters
    ----------
    max_source_count : int, default 10
        Most source views per reference view, ACMM's 10.
    best_angle : float, default radians(5)
        Triangulation angle of the highest score.
    narrow_width : float, default radians(1)
        Width of the score below ``best_angle``.
    wide_width : float, default radians(10)
        Width of the score above ``best_angle``.
    grid_size : int, default 16
        Points per side of the grid that stands in for sparse points.
    pair_batch_size : int, default 2**22
        Most pairs of observations scored at once, which bounds the memory;
        a point seen ``L`` times makes ``L^2`` pairs.

    Raises
    ------
    ValueError
        If a count is not positive or an angle not positive and finite.
    """

    max_source_count: int = 10
    best_angle: float = math.radians(5.0)
    narrow_width: float = math.radians(1.0)
    wide_width: float = math.radians(10.0)
    grid_size: int = 16
    pair_batch_size: int = 2**22

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.max_source_count < 1:
            raise ValueError(
                f"Invalid max source count: must be positive, got {self.max_source_count}."
            )
        if self.pair_batch_size < 1:
            raise ValueError(
                f"Invalid pair batch size: must be positive, got {self.pair_batch_size}."
            )
        if self.grid_size < 1:
            raise ValueError(
                f"Invalid grid size: must be positive, got {self.grid_size}."
            )
        for name, value in {
            "best_angle": self.best_angle,
            "narrow_width": self.narrow_width,
            "wide_width": self.wide_width,
        }.items():
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name.replace('_', ' ')}: must be positive and finite, got {value}."
                )

    def select(
        self,
        views: Sequence[PinholeView],
        sparse: SparseStructure | None,
        depth_ranges: Float64Array,
    ) -> SourceViews:
        """
        Return the source views of every view.

        Parameters
        ----------
        views : Sequence[PinholeView]
            The N views.
        sparse : SparseStructure or None
            Sparse points and their observations; None, or a structure without
            observations, uses the grid of points.
        depth_ranges : Float64Array
            Nearest and farthest depth of each view, (N, 2), for the grid.
        """
        centers = np.stack([view.center for view in views])
        count = len(views)
        if sparse is not None and sparse.image_indices.size:
            scores = self._pair_scores(centers, sparse)
        else:
            scores = np.stack(
                [
                    self._grid_scores(
                        views,
                        centers,
                        reference,
                        depth_ranges[reference : reference + 1].ravel(),
                    )
                    for reference in range(count)
                ]
            )
        np.fill_diagonal(scores, 0.0)
        indices: list[IntegerArray] = []
        ranked: list[Float64Array] = []
        for reference in range(count):
            score = scores[reference : reference + 1].ravel()
            order = np.argsort(-score, kind="stable")
            order = order[score[order] > 0.0][: self.max_source_count]
            indices.append(order)
            ranked.append(score[order])
        return SourceViews(indices=indices, scores=ranked)

    def _angle_scores(self, angles: Float64Array) -> Float64Array:
        # MVSNet's piecewise Gaussian of the triangulation angle.
        widths = np.where(angles <= self.best_angle, self.narrow_width, self.wide_width)
        return np.exp(-0.5 * ((angles - self.best_angle) / widths) ** 2)

    def _pair_scores(
        self, centers: Float64Array, sparse: SparseStructure
    ) -> Float64Array:
        # Summed scores of every pair of views over the points both observe,
        # (N, N): every pair of observations of a point, in batches of
        # points, Σ track_length² pairs in all.
        count = len(centers)
        images, points = sparse.distinct_observations
        order = np.argsort(points, kind="stable")
        images = images[order]
        points = points[order]
        scores = np.zeros(count * count)
        if len(points) == 0:
            return scores.reshape(count, count)
        starts = np.flatnonzero(np.concatenate(([True], points[1:] != points[:-1])))
        lengths = np.diff(np.append(starts, len(points)))
        pair_counts = lengths**2
        batches = (np.cumsum(pair_counts) - pair_counts) // self.pair_batch_size
        for tracks in np.split(
            np.arange(len(starts)), np.flatnonzero(np.diff(batches)) + 1
        ):
            track_starts = starts[tracks]
            track_lengths = lengths[tracks]
            # Every observation of a track pairs with every other one of it.
            members = np.repeat(track_starts, track_lengths) + _ranges(track_lengths)
            partner_counts = np.repeat(track_lengths, track_lengths)
            observation = np.repeat(members, partner_counts)
            partner = np.repeat(
                np.repeat(track_starts, track_lengths), partner_counts
            ) + _ranges(partner_counts)
            is_pair = np.not_equal(observation, partner)
            observation = observation[is_pair]
            partner = partner[is_pair]
            location = sparse.points[points[observation]]
            to_first = centers[images[observation]] - location
            to_second = centers[images[partner]] - location
            cosines = np.sum(to_first * to_second, axis=1) / np.maximum(
                np.linalg.norm(to_first, axis=1) * np.linalg.norm(to_second, axis=1),
                np.finfo(np.float64).tiny,
            )
            angles = np.arccos(np.clip(cosines, -1.0, 1.0))
            scores += np.bincount(
                images[observation] * count + images[partner],
                weights=self._angle_scores(angles),
                minlength=count * count,
            )
        return scores.reshape(count, count)

    def _grid_scores(
        self,
        views: Sequence[PinholeView],
        centers: Float64Array,
        reference: int,
        depth_range: Float64Array,
    ) -> Float64Array:
        # Summed scores of every view over the grid points it sees, (N,).
        points, visibility = self._grid(views, reference, depth_range)
        to_reference = centers[reference : reference + 1] - points
        to_others = centers[:, np.newaxis, :] - points[np.newaxis]
        cosines = np.sum(to_reference[np.newaxis] * to_others, axis=2) / np.maximum(
            np.linalg.norm(to_reference, axis=1)[np.newaxis]
            * np.linalg.norm(to_others, axis=2),
            np.finfo(np.float64).tiny,
        )
        weights = self._angle_scores(np.arccos(np.clip(cosines, -1.0, 1.0)))
        return np.sum(
            np.where(visibility & visibility[reference : reference + 1], weights, 0.0),
            axis=1,
        )

    def _grid(
        self, views: Sequence[PinholeView], reference: int, depth_range: Float64Array
    ) -> tuple[Float64Array, BoolArray]:
        # Grid points at the middle depth of the reference, seen where they
        # project into an image in front of its camera.
        view = views[reference]
        steps = (np.arange(self.grid_size) + 0.5) / self.grid_size
        u, v = np.meshgrid(steps * view.width - 0.5, steps * view.height - 0.5)
        pixels = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], axis=1)
        rays = pixels @ np.linalg.inv(view.matrix).T
        depth = math.sqrt(depth_range.item(0) * depth_range.item(1))
        points = (depth * rays - view.translation) @ view.rotation
        visibility = np.zeros((len(views), len(points)), dtype=np.bool_)
        for index, other in enumerate(views):
            camera = points @ other.rotation.T + other.translation
            projected = camera @ other.matrix.T
            z = projected[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                x = projected[:, 0] / z
                y = projected[:, 1] / z
            visibility[index] = (
                (z > 0.0)
                & (x >= -0.5)
                & (x <= other.width - 0.5)
                & (y >= -0.5)
                & (y <= other.height - 0.5)
            )
        return points, visibility


def _ranges(lengths: IntegerArray) -> IntegerArray:
    # 0, 1, ..., n - 1 for every length n, concatenated.
    total = int(np.sum(lengths))
    return np.arange(total) - np.repeat(np.cumsum(lengths) - lengths, lengths)
