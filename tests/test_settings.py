from __future__ import annotations

import math
from collections.abc import Callable

import pytest

from multi_view_stereo import (
    DepthRangeEstimator,
    FusionParameters,
    PatchMatchParameters,
    PinholeUndistorter,
    ReconstructionParameters,
    SourceViewSelector,
)

_ALLOWED: list[Callable[[], object]] = [
    lambda: SourceViewSelector(max_source_count=1, grid_size=1, pair_batch_size=1),
    lambda: DepthRangeEstimator(0.0, 100.0, margin=0.0, minimum_point_count=1),
    lambda: FusionParameters(minimum_view_count=1, max_cost=math.inf),
    lambda: PatchMatchParameters(
        window_radius=1,
        window_step=1,
        photometric_iterations=1,
        best_view_count=1,
        pixel_chunk_size=1,
    ),
    lambda: PatchMatchParameters(
        geometric_iterations=0,
        minimum_good_count=0,
        max_bad_count=0,
        cached_patch_samples=0,
        minimum_variance=0.0,
        geometric_weight=0.0,
        bad_threshold=2.0,
    ),
    lambda: ReconstructionParameters(image_scale=1.0, geometric_rounds=0),
    lambda: PinholeUndistorter((0.0, 1.0, 0.0)),
]

_REFUSED: list[Callable[[], object]] = [
    lambda: SourceViewSelector(max_source_count=0),
    lambda: SourceViewSelector(grid_size=0),
    lambda: SourceViewSelector(pair_batch_size=0),
    lambda: SourceViewSelector(best_angle=0.0),
    lambda: SourceViewSelector(narrow_width=math.inf),
    lambda: SourceViewSelector(wide_width=-0.1),
    lambda: DepthRangeEstimator(lower_percentile=-0.1),
    lambda: DepthRangeEstimator(upper_percentile=100.1),
    lambda: DepthRangeEstimator(50.0, 50.0),
    lambda: DepthRangeEstimator(margin=1.0),
    lambda: DepthRangeEstimator(margin=-0.1),
    lambda: DepthRangeEstimator(minimum_point_count=0),
    lambda: FusionParameters(max_reprojection_error=0.0),
    lambda: FusionParameters(max_relative_depth_error=math.inf),
    lambda: FusionParameters(max_normal_angle=0.0),
    lambda: FusionParameters(max_cost=0.0),
    lambda: FusionParameters(minimum_view_count=0),
    lambda: PatchMatchParameters(window_step=0),
    lambda: PatchMatchParameters(photometric_iterations=0),
    lambda: PatchMatchParameters(best_view_count=0),
    lambda: PatchMatchParameters(pixel_chunk_size=0),
    lambda: PatchMatchParameters(minimum_good_count=-1),
    lambda: PatchMatchParameters(max_bad_count=-1),
    lambda: PatchMatchParameters(cached_patch_samples=-1),
    lambda: PatchMatchParameters(geometric_max_error=0.0),
    lambda: PatchMatchParameters(threshold_decay=0.0),
    lambda: PatchMatchParameters(confidence_width=0.0),
    lambda: PatchMatchParameters(depth_perturbation=0.0),
    lambda: PatchMatchParameters(normal_perturbation=0.0),
    lambda: PatchMatchParameters(geometric_weight=-0.1),
    lambda: PatchMatchParameters(bad_threshold=2.1),
    lambda: ReconstructionParameters(image_scale=0.0),
    lambda: ReconstructionParameters(image_scale=1.1),
    lambda: ReconstructionParameters(geometric_rounds=-1),
    lambda: PinholeUndistorter((-0.1, 0.6, 0.5)),
    lambda: PinholeUndistorter((math.nan, 0.5, 0.5)),
    lambda: PinholeUndistorter((0.0, 0.0, 0.0)),
]


@pytest.mark.parametrize("build", _ALLOWED)
def test_settings_at_the_ends_of_their_ranges_are_allowed(
    build: Callable[[], object],
) -> None:
    _ = build()


@pytest.mark.parametrize("build", _REFUSED)
def test_settings_beyond_their_ranges_are_refused(
    build: Callable[[], object],
) -> None:
    with pytest.raises(ValueError, match="Invalid"):
        _ = build()


def test_a_dense_window_holds_every_offset_once() -> None:
    offsets = PatchMatchParameters(window_radius=1, window_step=1).window_offsets
    assert offsets[0] == (0, 0)
    assert sorted(offsets) == [(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1)]
