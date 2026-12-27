from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, Float64Array, IndexArray, Int64Array

from ..depth_map import DepthMap
from ..undistortion import PinholeView
from ..view_selection import SourceViews
from .fused_point_estimate import FusedPointEstimate
from .fusion_parameters import FusionParameters
from .point_cloud import PointCloud


@dataclass(frozen=True)
class DepthMapFuser:
    """
    Fuse depth maps into points where several views agree, in the manner of COLMAP.

    The views are visited in order. Every pixel of a view with a depth and
    not yet fused is lifted to a point and projected into the view's source
    views; a source agrees when its depth at the nearest pixel, not yet fused,
    matches the projected depth, its point projects back near the reference
    pixel, and the normals agree. A source pixel that several reference
    pixels agree with joins only the one it projects back nearest to. A point
    that enough views agree on takes the median or mean of their positions
    and colors and their mean normal, and the pixels behind it are marked
    fused, so that no view adds them again.

    Parameters
    ----------
    parameters : FusionParameters, optional
        Agreement checks.
    """

    parameters: FusionParameters = field(default_factory=FusionParameters)

    def fuse(
        self,
        views: Sequence[PinholeView],
        depth_maps: Sequence[DepthMap],
        source_views: SourceViews,
    ) -> PointCloud:
        """
        Return the fused points of every view.

        Parameters
        ----------
        views : Sequence[PinholeView]
            The N views, at the resolution of their depth maps.
        depth_maps : Sequence[DepthMap]
            The depth map of each view.
        source_views : SourceViews
            The views each view is checked against.

        Raises
        ------
        ValueError
            If the views and depth maps differ in number or size.
        """
        if len(views) != len(depth_maps):
            raise ValueError("Invalid depth maps: one per view.")
        if len(source_views.indices) != len(views):
            raise ValueError("Invalid source views: one entry per view.")
        for view, depth_map in zip(views, depth_maps, strict=True):
            if depth_map.depth.shape != view.gray.shape:
                raise ValueError("Invalid depth maps: must match the view sizes.")
        parameters = self.parameters
        is_fused = [np.zeros(view.gray.shape, dtype=np.bool_) for view in views]
        is_usable = [
            depth_map.is_valid & (depth_map.cost <= parameters.max_cost)
            for depth_map in depth_maps
        ]
        points: list[Float64Array] = []
        normals: list[Float64Array] = []
        colors: list[Float64Array] = []
        counts: list[Int64Array] = []
        for reference, view in enumerate(views):
            rows, columns = np.nonzero(is_usable[reference] & ~is_fused[reference])
            if len(rows) == 0:
                continue
            sources = source_views.of(reference)
            # Slot 0 holds the reference pixel, slot 1 + j its pixel in source j.
            slot_count = 1 + len(sources)
            slot_points = np.full((len(rows), slot_count, 3), np.nan)
            slot_normals = np.zeros((len(rows), slot_count, 3))
            slot_colors = np.full((len(rows), slot_count, 3), np.nan)
            is_agreeing = np.zeros((len(rows), slot_count), dtype=np.bool_)
            world, normal = self._lift(view, depth_maps[reference], rows, columns)
            slot_points[:, 0] = world
            slot_normals[:, 0] = normal
            slot_colors[:, 0] = view.color[rows, columns]
            is_agreeing[:, 0] = True
            claims: list[tuple[int, Int64Array]] = []
            for position in range(len(sources)):
                source = int(sources.item(position))
                slot = 1 + position
                (
                    rows_in_source,
                    columns_in_source,
                    is_agreed,
                    other_world,
                    other_normal,
                ) = self._agreement(
                    view,
                    views[source],
                    depth_maps[source],
                    is_usable[source] & ~is_fused[source],
                    world,
                    normal,
                    rows,
                    columns,
                )
                flat = rows_in_source * views[source].width + columns_in_source
                is_agreeing[:, slot] = is_agreed
                slot_points[is_agreed, slot] = other_world[is_agreed]
                slot_normals[is_agreed, slot] = other_normal[is_agreed]
                slot_colors[is_agreed, slot] = views[source].color[
                    rows_in_source[is_agreed], columns_in_source[is_agreed]
                ]
                claims.append((source, flat))
            counts_here = np.sum(is_agreeing, axis=1)
            is_kept = counts_here >= parameters.minimum_view_count
            is_fused[reference][rows[is_kept], columns[is_kept]] = True
            for position, (source, flat) in enumerate(claims):
                is_claimed = is_kept & is_agreeing[:, 1 + position]
                is_fused[source].reshape(-1)[flat[is_claimed]] = True
            kept_points = slot_points[is_kept]
            kept_colors = slot_colors[is_kept]
            match parameters.point_estimate:
                case FusedPointEstimate.MEDIAN:
                    points.append(np.nanmedian(kept_points, axis=1))
                    colors.append(np.nanmedian(kept_colors, axis=1))
                case FusedPointEstimate.MEAN:
                    points.append(np.nanmean(kept_points, axis=1))
                    colors.append(np.nanmean(kept_colors, axis=1))
            normal_sum = np.sum(slot_normals[is_kept], axis=1)
            normal_norms = np.linalg.norm(normal_sum, axis=1, keepdims=True)
            normals.append(
                normal_sum / np.maximum(normal_norms, np.finfo(np.float64).tiny)
            )
            counts.append(counts_here[is_kept].astype(np.int64))
        if not points:
            return PointCloud(
                points=np.empty((0, 3)),
                normals=np.empty((0, 3), dtype=np.float32),
                colors=np.empty((0, 3), dtype=np.uint8),
                view_counts=np.empty(0, dtype=np.int64),
            )
        return PointCloud(
            points=np.concatenate(points),
            normals=np.concatenate(normals).astype(np.float32),
            colors=np.clip(np.round(np.concatenate(colors)), 0, 255).astype(np.uint8),
            view_counts=np.concatenate(counts),
        )

    def _agreement(
        self,
        view: PinholeView,
        other: PinholeView,
        other_map: DepthMap,
        is_available: BoolArray,
        world: Float64Array,
        normal: Float64Array,
        rows: IndexArray,
        columns: IndexArray,
    ) -> tuple[IndexArray, IndexArray, BoolArray, Float64Array, Float64Array]:
        # The nearest pixels of the reference points in another view, whether
        # each agrees, and the other view's points and normals there. When
        # several reference pixels agree with one pixel of the other view,
        # only the one it projects back nearest to claims it.
        parameters = self.parameters
        u, v, z = self._project(other, world)
        is_inside = (
            (z > 0.0)
            & (u >= 0.0)
            & (u <= other.width - 1.0)
            & (v >= 0.0)
            & (v <= other.height - 1.0)
        )
        other_columns = np.where(is_inside, u, 0.0).astype(np.intp)
        other_rows = np.where(is_inside, v, 0.0).astype(np.intp)
        other_depth = other_map.depth[other_rows, other_columns].astype(np.float64)
        is_agreed: BoolArray = (
            is_inside
            & is_available[other_rows, other_columns]
            & (
                np.abs(z - other_depth)
                <= parameters.max_relative_depth_error * other_depth
            )
        )
        other_world, other_normal = self._lift(
            other, other_map, other_rows, other_columns
        )
        back_u, back_v, back_z = self._project(view, other_world, is_rounded=False)
        with np.errstate(invalid="ignore"):
            error = np.hypot(back_u - columns, back_v - rows)
            is_agreed &= (back_z > 0.0) & (error <= parameters.max_reprojection_error)
        is_agreed &= np.sum(other_normal * normal, axis=1) >= math.cos(
            parameters.max_normal_angle
        )
        candidates = np.flatnonzero(is_agreed)
        flat = other_rows[candidates] * other.width + other_columns[candidates]
        order = np.lexsort((error[candidates], flat))
        _, first = np.unique(flat[order], return_index=True)
        is_agreed = np.zeros_like(is_agreed)
        is_agreed[candidates[order[first]]] = True
        return other_rows, other_columns, is_agreed, other_world, other_normal

    @staticmethod
    def _lift(
        view: PinholeView,
        depth_map: DepthMap,
        rows: IndexArray,
        columns: IndexArray,
    ) -> tuple[Float64Array, Float64Array]:
        # World points and normals of pixels.
        matrix = view.matrix
        depth = depth_map.depth[rows, columns].astype(np.float64)
        camera = np.stack(
            (
                (columns - matrix.item(0, 2)) / matrix.item(0, 0) * depth,
                (rows - matrix.item(1, 2)) / matrix.item(1, 1) * depth,
                depth,
            ),
            axis=1,
        )
        world = (camera - view.translation) @ view.rotation
        normal = depth_map.normal[rows, columns].astype(np.float64) @ view.rotation
        return world, normal

    @staticmethod
    def _project(
        view: PinholeView, world: Float64Array, is_rounded: bool = True
    ) -> tuple[Float64Array, Float64Array, Float64Array]:
        # Columns, rows, and depths of world points in a view; the pixel
        # coordinates are rounded to the nearest pixel when asked, and are not
        # finite behind the camera.
        camera = world @ view.rotation.T + view.translation
        matrix = view.matrix
        depth = camera[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = camera[:, 0] / depth * matrix.item(0, 0) + matrix.item(0, 2)
            v = camera[:, 1] / depth * matrix.item(1, 1) + matrix.item(1, 2)
        if is_rounded:
            return np.round(u), np.round(v), depth
        return u, v, depth
