from __future__ import annotations

import numpy as np
import pytest

from multi_view_stereo import DepthMap


def _map(depth: list[list[float]], cost: list[list[float]]) -> DepthMap:
    depths = np.array(depth, dtype=np.float32)
    return DepthMap(
        depth=depths,
        normal=np.zeros((*depths.shape, 3), dtype=np.float32),
        cost=np.array(cost, dtype=np.float32),
    )


def test_filtering_drops_only_the_depths_that_cost_more() -> None:
    depth_map = _map([[1.0, 2.0, 0.0, 4.0]], [[0.25, 0.5, 0.1, 0.75]])
    np.testing.assert_array_equal(depth_map.is_valid, [[True, True, False, True]])
    kept = depth_map.filtered(0.5)
    np.testing.assert_array_equal(kept.depth, [[1.0, 2.0, 0.0, 0.0]])
    np.testing.assert_array_equal(kept.cost, depth_map.cost)


@pytest.mark.parametrize("depth", [-1.0, float("nan"), float("inf")])
def test_depths_are_finite_and_not_negative(depth: float) -> None:
    with pytest.raises(ValueError, match="finite and not negative"):
        _ = _map([[1.0, depth]], [[0.0, 0.0]])


def test_the_arrays_share_one_size_and_are_kept_as_copies() -> None:
    with pytest.raises(ValueError, match="must agree"):
        _ = _map([[1.0, 2.0]], [[0.0]])
    depth = np.ones((2, 2), dtype=np.float32)
    depth_map = DepthMap(
        depth, np.zeros((2, 2, 3), dtype=np.float32), np.zeros((2, 2), np.float32)
    )
    depth[0, 0] = 9.0
    assert depth_map.depth.item(0, 0) == 1.0
    assert not depth_map.depth.flags.writeable
