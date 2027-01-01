from __future__ import annotations

import numpy as np
import pytest
from array_type import NumericArray
from camera_parameter import PinholeCameraModel
from rotation import RotationMatrix

from multi_view_stereo import SparseStructure, StereoScene, StereoView

from .textured_scene import TexturedScene


def _view(
    image: NumericArray,
) -> StereoView[PinholeCameraModel, RotationMatrix]:
    scene, _ = TexturedScene(view_count=2, width=8, height=6, focal=8.0).scene()
    return StereoView(image=image, camera=scene.views[0].camera)


def test_view_stores_a_read_only_image_of_the_camera_size() -> None:
    image = np.zeros((6, 8, 3), dtype=np.uint8)
    view = _view(image)
    assert (view.height, view.width) == (6, 8)
    assert not view.image.flags.writeable


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((6, 8, 2)),
        np.zeros((5, 8)),
        np.full((6, 8), np.nan),
        np.full((6, 8), 1.5),
        np.zeros((6, 8), dtype=np.uint16),
    ],
)
def test_view_rejects_images_that_do_not_fit_its_camera(
    image: NumericArray,
) -> None:
    with pytest.raises(ValueError, match="Invalid image"):
        _ = _view(image)


def test_sparse_structure_lists_the_points_a_view_observes() -> None:
    sparse = SparseStructure(
        points=np.zeros((3, 3)),
        image_indices=np.array([0, 1, 1, 0]),
        point_indices=np.array([2, 0, 1, 0]),
    )
    np.testing.assert_array_equal(sparse.observed_points(0), [0, 2])
    np.testing.assert_array_equal(sparse.observed_points(1), [0, 1])


def test_sparse_structure_rejects_mismatched_observations() -> None:
    with pytest.raises(ValueError, match="Invalid"):
        _ = SparseStructure(np.zeros((3, 3)), np.array([0, 1]), np.array([0]))


def test_scene_needs_two_views_and_bounded_depths() -> None:
    scene, _ = TexturedScene(view_count=3, width=8, height=6, focal=8.0).scene()
    views = scene.views
    with pytest.raises(ValueError, match="at least two"):
        _ = StereoScene(views=views[:1], depth_ranges=np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="depth ranges"):
        _ = StereoScene(
            views=views, depth_ranges=np.array([[1.0, 2.0], [2.0, 1.0], [1.0, 2.0]])
        )
    with pytest.raises(ValueError, match="image indices"):
        _ = StereoScene(
            views=views,
            sparse=SparseStructure(np.zeros((1, 3)), np.array([3]), np.array([0])),
        )
    with pytest.raises(ValueError):
        _ = StereoScene(views=views)


def test_sparse_structure_rejects_points_and_indices_that_do_not_exist() -> None:
    zero = np.array([0])
    with pytest.raises(ValueError, match="Invalid points"):
        _ = SparseStructure(np.zeros((3, 2)), zero, zero)
    with pytest.raises(ValueError, match="Invalid points"):
        _ = SparseStructure(np.full((3, 3), np.nan), zero, zero)
    for index in (-1, 3):
        with pytest.raises(ValueError, match="Invalid point indices"):
            _ = SparseStructure(np.zeros((3, 3)), zero, np.array([index]))
    with pytest.raises(ValueError, match="Invalid image indices"):
        _ = SparseStructure(np.zeros((3, 3)), np.array([-1]), zero)


def test_a_point_observed_twice_by_a_view_counts_once() -> None:
    sparse = SparseStructure(
        np.zeros((3, 3)), np.array([1, 0, 1, 1]), np.array([2, 2, 0, 2])
    )
    images, points = sparse.distinct_observations
    np.testing.assert_array_equal(images, [0, 1, 1])
    np.testing.assert_array_equal(points, [2, 0, 2])


def test_a_scene_without_sparse_points_needs_depth_ranges() -> None:
    scene, _ = TexturedScene(view_count=3, width=8, height=6, focal=8.0).scene()
    assert scene.view_count == 3
    with pytest.raises(ValueError, match="sparse points or depth ranges"):
        _ = StereoScene(views=scene.views)
