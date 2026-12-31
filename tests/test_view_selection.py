from __future__ import annotations

import numpy as np
import pytest

from multi_view_stereo import (
    DepthRangeEstimator,
    PinholeUndistorter,
    SourceViews,
    SourceViewSelector,
    SparseStructure,
)

from .textured_scene import TexturedScene


def test_neighbors_on_the_arc_are_the_best_sources() -> None:
    scene, _ = TexturedScene(view_count=6, width=32, height=24, focal=30.0).scene()
    views = [PinholeUndistorter().undistort(view) for view in scene.views]
    assert scene.sparse is not None
    ranges = DepthRangeEstimator().estimate(views, scene.sparse)
    for sparse in (scene.sparse, None):
        sources = SourceViewSelector(max_source_count=2).select(views, sparse, ranges)
        np.testing.assert_array_equal(np.sort(sources.get_sources(2)), [1, 3])
        np.testing.assert_array_equal(sources.get_sources(0), [1, 2])
        assert np.all(np.diff(sources.scores[2]) <= 0.0)
        assert 2 not in sources.get_sources(2)


def test_a_structure_without_observations_leaves_the_choice_to_the_grid() -> None:
    scene, _ = TexturedScene(view_count=4, width=32, height=24, focal=30.0).scene()
    views = [PinholeUndistorter().undistort(view) for view in scene.views]
    ranges = np.array([[3.0, 25.0]] * 4)
    nothing = np.empty(0, dtype=np.int64)
    empty = SparseStructure(np.empty((0, 3)), nothing, nothing)
    expected = SourceViewSelector().select(views, None, ranges)
    sources = SourceViewSelector().select(views, empty, ranges)
    for reference in range(4):
        assert len(sources.get_sources(reference)) == 3
        np.testing.assert_array_equal(
            sources.get_sources(reference), expected.get_sources(reference)
        )


def test_depth_ranges_cover_the_sparse_points_with_a_margin() -> None:
    scene, truths = TexturedScene(view_count=3, width=32, height=24, focal=30.0).scene()
    assert scene.sparse is not None
    views = [PinholeUndistorter().undistort(view) for view in scene.views]
    ranges = DepthRangeEstimator(lower_percentile=0.0, upper_percentile=100.0).estimate(
        views, scene.sparse
    )
    depths = np.stack(
        [scene.sparse.points @ view.rotation.T + view.translation for view in views]
    )[..., 2]
    np.testing.assert_allclose(ranges[:, 0], np.min(depths, axis=1) * 0.75)
    np.testing.assert_allclose(ranges[:, 1], np.max(depths, axis=1) * 1.25)
    assert len(truths) == 3


def test_views_with_too_few_points_get_no_depth_range() -> None:
    scene, _ = TexturedScene(view_count=2, width=32, height=24, focal=30.0).scene()
    assert scene.sparse is not None
    views = [PinholeUndistorter().undistort(view) for view in scene.views]
    ranges = DepthRangeEstimator(minimum_point_count=10_000).estimate(
        views, scene.sparse
    )
    assert np.all(np.isnan(ranges))


def test_pair_scores_match_a_direct_sum() -> None:
    scene, _ = TexturedScene(view_count=5, width=32, height=24, focal=30.0).scene()
    assert scene.sparse is not None
    views = [PinholeUndistorter().undistort(view) for view in scene.views]
    ranges = DepthRangeEstimator().estimate(views, scene.sparse)
    selector = SourceViewSelector(max_source_count=4, pair_batch_size=7)
    sources = selector.select(views, scene.sparse, ranges)
    centers = np.stack([view.center for view in views])
    points = scene.sparse.points
    for reference in range(5):
        for position in range(len(sources.get_sources(reference))):
            other = int(sources.get_sources(reference).item(position))
            to_reference = centers[reference : reference + 1] - points
            to_other = centers[other : other + 1] - points
            cosines = np.sum(to_reference * to_other, axis=1) / (
                np.linalg.norm(to_reference, axis=1) * np.linalg.norm(to_other, axis=1)
            )
            angles = np.arccos(np.clip(cosines, -1.0, 1.0))
            widths = np.where(
                angles <= selector.best_angle,
                selector.narrow_width,
                selector.wide_width,
            )
            terms = np.exp(-0.5 * ((angles - selector.best_angle) / widths) ** 2)
            expected = np.sum(np.asarray(terms, dtype=np.float64), keepdims=True).item()
            np.testing.assert_allclose(
                sources.scores[reference].item(position), expected, rtol=1e-9
            )


def test_source_views_reject_mismatched_entries() -> None:
    with pytest.raises(ValueError, match="Invalid source views"):
        _ = SourceViews(indices=[np.array([1, 2])], scores=[np.array([1.0])])
    with pytest.raises(ValueError, match="Invalid source views"):
        _ = SourceViews(indices=[np.array([1])], scores=[])
    for indices, scores in (
        ([np.array([0]), np.array([0])], [np.ones(1), np.ones(1)]),
        ([np.array([2]), np.array([0])], [np.ones(1), np.ones(1)]),
        ([np.array([1, 1]), np.array([0])], [np.ones(2), np.ones(1)]),
        (
            [np.array([1, 2]), np.array([0]), np.array([0])],
            [np.array([1.0, 2.0]), np.ones(1), np.ones(1)],
        ),
    ):
        with pytest.raises(ValueError, match="Invalid source views"):
            _ = SourceViews(indices=indices, scores=scores)
