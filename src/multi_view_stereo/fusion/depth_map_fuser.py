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

_MERGED_POINT_COUNT = 2**16
"""Points merged at once, which bounds the memory of their pixels in every view."""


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
            sources = source_views.get_sources(reference)
            world, normal = self._lift(view, depth_maps[reference], rows, columns)
            agreeing_pixels = np.empty((len(sources), len(rows)), dtype=np.int64)
            is_agreeing = np.empty((len(sources), len(rows)), dtype=np.bool_)
            for position in range(len(sources)):
                source = int(sources.item(position))
                agreeing_pixels[position], is_agreeing[position] = self._agreement(
                    view,
                    views[source],
                    depth_maps[source],
                    is_usable[source] & ~is_fused[source],
                    world,
                    normal,
                    rows,
                    columns,
                )
            counts_here = 1 + np.sum(is_agreeing, axis=0)
            kept = np.flatnonzero(counts_here >= parameters.minimum_view_count)
            is_fused[reference][rows[kept], columns[kept]] = True
            agreeing_pixels = agreeing_pixels[:, kept]
            is_agreeing = is_agreeing[:, kept]
            for position in range(len(sources)):
                source = int(sources.item(position))
                slot = slice(position, position + 1)
                claimed = agreeing_pixels[slot][is_agreeing[slot]]
                is_fused[source].reshape(-1)[claimed] = True
            members = [
                reference,
                *(int(sources.item(position)) for position in range(len(sources))),
            ]
            pixels = np.concatenate(
                ((rows * view.width + columns)[np.newaxis, kept], agreeing_pixels)
            )
            is_member = np.concatenate(
                (np.ones((1, len(kept)), dtype=np.bool_), is_agreeing)
            )
            for start in range(0, len(kept), _MERGED_POINT_COUNT):
                block = slice(start, start + _MERGED_POINT_COUNT)
                merged = self._merge(
                    [views[member] for member in members],
                    [depth_maps[member] for member in members],
                    pixels[:, block],
                    is_member[:, block],
                )
                points.append(merged[0])
                normals.append(merged[1])
                colors.append(merged[2])
            counts.append(counts_here[kept].astype(np.int64))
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

    def _merge(
        self,
        views: Sequence[PinholeView],
        depth_maps: Sequence[DepthMap],
        pixels: Int64Array,
        is_member: BoolArray,
    ) -> tuple[Float64Array, Float64Array, Float64Array]:
        # The position, normal and color of points from their flat pixels in the
        # views, (V, P), where they are members.
        shape = (int(np.size(pixels, 1)), len(views), 3)
        member_points = np.full(shape, np.nan)
        member_colors = np.full(shape, np.nan)
        normal_sums = np.zeros((shape[0], 3))
        for position, (view, depth_map) in enumerate(
            zip(views, depth_maps, strict=True)
        ):
            slot = slice(position, position + 1)
            selected = np.flatnonzero(is_member[slot])
            flat = pixels[slot][is_member[slot]]
            rows, columns = flat // view.width, flat % view.width
            world, normal = self._lift(view, depth_map, rows, columns)
            member_points[selected, position] = world
            member_colors[selected, position] = view.color[rows, columns]
            normal_sums[selected] += normal
        lengths = np.linalg.norm(normal_sums, axis=1, keepdims=True)
        unit_normals = normal_sums / np.maximum(lengths, np.finfo(np.float64).tiny)
        match self.parameters.point_estimate:
            case FusedPointEstimate.MEDIAN:
                return (
                    np.nanmedian(member_points, axis=1),
                    unit_normals,
                    np.nanmedian(member_colors, axis=1),
                )
            case FusedPointEstimate.MEAN:
                return (
                    np.nanmean(member_points, axis=1),
                    unit_normals,
                    np.nanmean(member_colors, axis=1),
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
    ) -> tuple[Int64Array, BoolArray]:
        # The flat nearest pixels of the reference points in another view and
        # whether each agrees. When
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
            min(parameters.max_normal_angle, math.pi)
        )
        candidates = np.flatnonzero(is_agreed)
        flat = (other_rows * other.width + other_columns).astype(np.int64)
        order = np.lexsort((error[candidates], flat[candidates]))
        _, first = np.unique(flat[candidates[order]], return_index=True)
        is_agreed = np.zeros_like(is_agreed)
        is_agreed[candidates[order[first]]] = True
        return flat, is_agreed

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
