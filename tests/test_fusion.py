from __future__ import annotations

import math
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from multi_view_stereo import (
    DepthMap,
    DepthMapFuser,
    FusedPointEstimate,
    FusionParameters,
    PinholeUndistorter,
    PinholeView,
    PointCloud,
    SourceViews,
)

from .textured_scene import TexturedScene


def _true_maps(
    generator: TexturedScene,
) -> tuple[list[PinholeView], list[DepthMap], SourceViews]:
    scene, truths = generator.scene()
    views = [PinholeUndistorter().undistort(view) for view in scene.views]
    maps = [
        DepthMap(
            depth=truth.astype(np.float32),
            normal=np.tile(
                np.array([0.0, 0.0, -1.0], dtype=np.float32), (*truth.shape, 1)
            ),
            cost=np.zeros(truth.shape, dtype=np.float32),
        )
        for truth in truths
    ]
    count = len(views)
    sources = SourceViews(
        indices=[
            np.array([other for other in range(count) if other != index])
            for index in range(count)
        ],
        scores=[np.ones(count - 1) for _ in range(count)],
    )
    return views, maps, sources


@pytest.mark.parametrize("estimate", list(FusedPointEstimate))
def test_fused_true_depths_lie_on_the_surfaces(estimate: FusedPointEstimate) -> None:
    generator = TexturedScene(view_count=4, width=48, height=36, focal=45.0)
    views, maps, sources = _true_maps(generator)
    fuser = DepthMapFuser(
        FusionParameters(max_normal_angle=np.pi, point_estimate=estimate)
    )
    cloud = fuser.fuse(views, maps, sources)
    assert len(cloud.points) > 500
    assert np.all(cloud.view_counts >= 3)
    points = cloud.points
    on_ground = np.abs(points[:, 2])
    on_sphere = np.abs(
        np.linalg.norm(points - [0.0, 0.0, generator.radius], axis=1) - 1.0
    )
    assert np.percentile(np.minimum(on_ground, on_sphere), 99) < 0.02
    strict = DepthMapFuser(
        FusionParameters(max_normal_angle=np.pi, minimum_view_count=5)
    )
    assert len(strict.fuse(views, maps, sources).points) == 0


def test_every_pixel_joins_at_most_one_point() -> None:
    views, maps, sources = _true_maps(
        TexturedScene(view_count=4, width=96, height=72, focal=90.0)
    )
    cloud = DepthMapFuser(FusionParameters(max_normal_angle=np.pi)).fuse(
        views, maps, sources
    )
    pixel_count = sum(int(np.sum(depth_map.is_valid)) for depth_map in maps)
    assert int(np.sum(cloud.view_counts)) <= pixel_count
    # A point cannot have more agreeing pixels than views.
    assert int(np.max(cloud.view_counts)) <= len(views)


def test_disagreeing_normals_and_costly_depths_are_not_fused() -> None:
    views, maps, sources = _true_maps(
        TexturedScene(view_count=4, width=48, height=36, focal=45.0)
    )
    loose = DepthMapFuser(FusionParameters(max_normal_angle=np.pi)).fuse(
        views, maps, sources
    )
    # The same camera-frame normal in every view points differently in the world.
    tight = DepthMapFuser(FusionParameters(max_normal_angle=math.radians(1.0))).fuse(
        views, maps, sources
    )
    assert len(tight.points) < len(loose.points)
    costly = [
        DepthMap(
            depth=depth_map.depth,
            normal=depth_map.normal,
            cost=np.full_like(depth_map.cost, 1.5),
        )
        for depth_map in maps
    ]
    fuser = DepthMapFuser(FusionParameters(max_normal_angle=np.pi, max_cost=1.0))
    assert len(fuser.fuse(views, costly, sources).points) == 0


def test_normal_angles_beyond_pi_accept_any_normals() -> None:
    views, maps, sources = _true_maps(
        TexturedScene(view_count=4, width=48, height=36, focal=45.0)
    )
    counts = [
        len(
            DepthMapFuser(FusionParameters(max_normal_angle=angle)).fuse(
                views, maps, sources
            )
        )
        for angle in (math.pi, 2.0 * math.pi)
    ]
    assert counts[0] == counts[1] > 0


def test_fusion_holds_only_a_block_of_pixels_of_every_view() -> None:
    views, maps, sources = _true_maps(
        TexturedScene(view_count=5, width=400, height=300, focal=380.0)
    )
    fuser = DepthMapFuser(FusionParameters(max_normal_angle=math.pi))
    tracemalloc.start()
    try:
        cloud = fuser.fuse(views, maps, sources)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(cloud) > 100_000
    assert peak < 700 * 400 * 300


def test_point_clouds_reject_transposed_tables() -> None:
    with pytest.raises(ValueError, match="Invalid point cloud"):
        _ = PointCloud(
            points=np.zeros((3, 4)),
            normals=np.zeros((4, 3), dtype=np.float32),
            colors=np.zeros((4, 3), dtype=np.uint8),
            view_counts=np.zeros(4, dtype=np.int64),
        )


def test_point_clouds_write_binary_ply(tmp_path: Path) -> None:
    cloud = PointCloud(
        points=np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]),
        normals=np.zeros((2, 3), dtype=np.float32),
        colors=np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8),
        view_counts=np.array([3, 4]),
    )
    path = tmp_path / "cloud.ply"
    cloud.write_ply(path)
    data = path.read_bytes()
    header, body = data.split(b"end_header\n", 1)
    assert b"format binary_little_endian 1.0" in header
    assert b"element vertex 2" in header
    record = np.dtype(
        [
            ("position", "<f8", 3),
            ("normal", "<f4", 3),
            ("color", "u1", 3),
        ]
    )
    rows = np.frombuffer(body, dtype=record)
    np.testing.assert_array_equal(rows["position"], cloud.points)
    np.testing.assert_array_equal(rows["normal"], cloud.normals)
    np.testing.assert_array_equal(rows["color"], cloud.colors)


def test_a_single_view_suffices_if_asked_for() -> None:
    views, maps, _ = _true_maps(
        TexturedScene(view_count=2, width=16, height=12, focal=15.0)
    )
    nobody = SourceViews(
        indices=[np.empty(0, dtype=np.int64)] * 2, scores=[np.empty(0)] * 2
    )
    cloud = DepthMapFuser(FusionParameters(minimum_view_count=1)).fuse(
        views, maps, nobody
    )
    assert len(cloud) == sum(int(np.sum(depth.is_valid)) for depth in maps)
    assert np.all(np.equal(cloud.view_counts, 1))


def test_fusion_refuses_maps_that_do_not_belong_to_the_views() -> None:
    views, maps, sources = _true_maps(
        TexturedScene(view_count=3, width=16, height=12, focal=15.0)
    )
    fuser = DepthMapFuser()
    with pytest.raises(ValueError, match="one per view"):
        _ = fuser.fuse(views, maps[:2], sources)
    nothing = SourceViews(indices=[], scores=[])
    with pytest.raises(ValueError, match="one entry per view"):
        _ = fuser.fuse(views, maps, nothing)
    half = [view.scaled(0.5) for view in views]
    with pytest.raises(ValueError, match="match the view sizes"):
        _ = fuser.fuse(half, maps, sources)


def test_point_clouds_keep_read_only_copies() -> None:
    points = np.zeros((1, 3))
    cloud = PointCloud(
        points=points,
        normals=np.zeros((1, 3), dtype=np.float32),
        colors=np.zeros((1, 3), dtype=np.uint8),
        view_counts=np.array([2]),
    )
    points[0, 0] = 5.0
    assert cloud.points.item(0, 0) == 0.0
    assert not cloud.points.flags.writeable
