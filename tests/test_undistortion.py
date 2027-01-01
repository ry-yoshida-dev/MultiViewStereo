from __future__ import annotations

import numpy as np
import pytest
from array_type import NumericArray
from camera_parameter import (
    PinholeCameraModel,
    PixelOrigin,
    RadialTangentialCameraModel,
    SingleCameraParameter,
    SingleIntrinsic,
)
from rotation import RotationMatrix

from multi_view_stereo import PinholeUndistorter, PinholeView, StereoView

from .textured_scene import TexturedScene


def test_pinhole_views_pass_through_unchanged() -> None:
    scene, _ = TexturedScene(view_count=2).scene()
    view = scene.views[0]
    pinhole = PinholeUndistorter().undistort(view)
    np.testing.assert_allclose(pinhole.gray, view.image, atol=1e-6)
    assert pinhole.is_valid.all()
    np.testing.assert_allclose(pinhole.matrix, TexturedScene().matrix())


def test_distorted_views_render_as_their_pinhole_camera_sees() -> None:
    generator = TexturedScene(view_count=2, width=160, height=120, focal=150.0)
    rotation, translation = generator.cameras()[0]
    model = RadialTangentialCameraModel.create(
        fx=150.0, fy=150.0, cx=79.5, cy=59.5, k1=-0.2, k2=0.05, p1=1e-3
    )
    distorted, _ = generator.render(rotation, translation, model)
    expected, _ = generator.render(rotation, translation)
    scene, _ = generator.scene()
    camera = scene.views[0].camera
    view = StereoView(
        image=distorted,
        camera=SingleCameraParameter(
            intrinsic=SingleIntrinsic(
                camera_model=model,
                image_size=np.array([160, 120]),
                pixel_origin=PixelOrigin.CENTER,
            ),
            extrinsic=camera.extrinsic,
        ),
    )
    pinhole = PinholeUndistorter().undistort(view)
    np.testing.assert_allclose(pinhole.matrix, generator.matrix())
    interior = np.zeros_like(pinhole.is_valid)
    interior[10:-10, 10:-10] = True
    assert pinhole.is_valid[interior].all()
    error = np.abs(pinhole.gray - expected)[interior]
    assert np.median(error) < 0.01


def test_skewed_pinholes_resample_and_gray_or_float_images_convert() -> None:
    generator = TexturedScene(view_count=2, width=64, height=48, focal=60.0)
    scene, _ = generator.scene()
    camera = scene.views[0].camera
    skewed = SingleCameraParameter(
        intrinsic=SingleIntrinsic(
            camera_model=PinholeCameraModel.create(
                fx=60.0, fy=60.0, cx=31.5, cy=23.5, skew=0.5
            ),
            image_size=np.array([64, 48]),
            pixel_origin=PixelOrigin.CENTER,
        ),
        extrinsic=camera.extrinsic,
    )
    gray = np.asarray(scene.views[0].image, dtype=np.float64)
    pinhole = PinholeUndistorter().undistort(StereoView(image=gray, camera=skewed))
    assert pinhole.matrix.item(0, 1) == 0.0
    assert pinhole.color.shape == (48, 64, 3)
    # Without skew, a float gray image comes back as it was.
    plain = PinholeUndistorter().undistort(StereoView(image=gray, camera=camera))
    np.testing.assert_allclose(plain.gray, gray, atol=1e-6)
    np.testing.assert_array_equal(plain.color[..., 0], np.round(gray * 255.0))


def test_scaling_maps_the_camera_matrix_with_the_pixel_centers() -> None:
    scene, _ = TexturedScene(view_count=2, width=96, height=72).scene()
    pinhole = PinholeUndistorter().undistort(scene.views[0])
    half = pinhole.scaled(0.5)
    assert (half.height, half.width) == (36, 48)
    matrix = pinhole.matrix
    expected = matrix.copy()
    expected[:2] /= 2.0
    expected[:2, 2] = (matrix[:2, 2] + 0.5) / 2.0 - 0.5
    np.testing.assert_allclose(half.matrix, expected)
    np.testing.assert_array_equal(half.rotation, pinhole.rotation)
    odd = pinhole.scaled(0.3)
    assert (odd.height, odd.width) == (22, 29)
    np.testing.assert_allclose(odd.matrix.item(0, 0), matrix.item(0, 0) * 29 / 96)
    np.testing.assert_allclose(
        odd.matrix.item(1, 2), 22 / 72 * (matrix.item(1, 2) + 0.5) - 0.5
    )


def test_scaling_keeps_pixels_whose_footprint_is_valid() -> None:
    scene, _ = TexturedScene(view_count=2, width=96, height=72).scene()
    pinhole = PinholeUndistorter().undistort(scene.views[0])
    is_valid = np.ones((72, 96), dtype=np.bool_)
    is_valid[:, :48] = False
    masked = PinholeView(
        gray=pinhole.gray,
        color=pinhole.color,
        is_valid=is_valid,
        matrix=pinhole.matrix,
        rotation=pinhole.rotation,
        translation=pinhole.translation,
    )
    half = masked.scaled(0.5)
    assert not half.is_valid[:, :23].any()
    assert half.is_valid[:, 25:].all()


def test_scaled_pixels_average_valid_pixels_only() -> None:
    is_valid = np.ones((40, 40), dtype=np.bool_)
    is_valid[:, :20] = False
    view = PinholeView(
        gray=np.where(is_valid, 0.8, 0.0).astype(np.float32),
        color=np.where(is_valid[..., np.newaxis], 204, 0).astype(np.uint8)
        * np.ones(3, dtype=np.uint8),
        is_valid=is_valid,
        matrix=np.array([[40.0, 0.0, 19.5], [0.0, 40.0, 19.5], [0.0, 0.0, 1.0]]),
        rotation=np.eye(3),
        translation=np.zeros(3),
    )
    scaled = view.scaled(0.3, minimum_validity=0.5)
    # The column that straddles the border is valid as well.
    assert int(np.sum(scaled.is_valid)) == 6 * scaled.height
    np.testing.assert_allclose(scaled.gray[scaled.is_valid], 0.8, rtol=1e-5)
    np.testing.assert_array_equal(scaled.color[scaled.is_valid], 204)


def _skewed(
    image: NumericArray, skew: float
) -> StereoView[PinholeCameraModel, RotationMatrix]:
    """Return a 12 x 10 view whose rows shift by ``skew`` / 10 pixels each."""
    scene, _ = TexturedScene(view_count=2, width=12, height=10, focal=10.0).scene()
    return StereoView(
        image=image,
        camera=SingleCameraParameter(
            intrinsic=SingleIntrinsic(
                camera_model=PinholeCameraModel.create(
                    fx=10.0, fy=10.0, cx=5.5, cy=4.5, skew=skew
                ),
                image_size=np.array([12, 10]),
                pixel_origin=PixelOrigin.CENTER,
            ),
            extrinsic=scene.views[0].camera.extrinsic,
        ),
    )


def test_resampling_interpolates_up_to_the_last_row_and_column() -> None:
    rows = np.repeat(np.arange(10.0), 12).reshape(10, 12)
    columns = np.tile(np.arange(12.0), 10).reshape(10, 12)
    # A plane of gray values is reproduced exactly by bilinear interpolation.
    view = _skewed((5.0 * columns + 7.0 * rows + 10.0) / 255.0, 2.0)
    pinhole = PinholeUndistorter().undistort(view)
    sources = columns + 0.2 * (rows - 4.5)
    is_seen = (sources >= 0.0) & (sources <= 11.0)
    assert pinhole.is_valid[is_seen].all()
    expected = (5.0 * sources + 7.0 * rows + 10.0) / 255.0
    np.testing.assert_allclose(pinhole.gray[is_seen], expected[is_seen], atol=1e-5)
    assert np.any(is_seen[9:10])
    is_lost = ~pinhole.is_valid
    assert is_lost.any()
    assert not pinhole.gray[is_lost].any()
    assert not pinhole.color[is_lost].any()


def test_luminance_weighs_the_colors_of_byte_images() -> None:
    color = np.zeros((10, 12, 3), dtype=np.uint8)
    color[:, :4, 0] = 200
    color[:, 4:8, 1] = 200
    color[:, 8:, 2] = 200
    pinhole = PinholeUndistorter((2.0, 1.0, 1.0)).undistort(_skewed(color, 0.0))
    np.testing.assert_array_equal(pinhole.color, color)
    luminance = 200.0 / 255.0 * np.repeat([0.5, 0.25, 0.25], 4)
    np.testing.assert_allclose(pinhole.gray, np.tile(luminance, (10, 1)), rtol=1e-6)
    gray = np.full((10, 12), 51, dtype=np.uint8)
    plain = PinholeUndistorter().undistort(_skewed(gray, 0.0))
    np.testing.assert_allclose(plain.gray, 0.2, rtol=1e-6)


def _pinhole(
    gray_size: tuple[int, int] = (4, 6),
    color_size: tuple[int, int, int] = (4, 6, 3),
    matrix: tuple[float, float, float, float] = (5.0, 0.0, 0.0, 5.0),
    translation_size: int = 3,
) -> PinholeView:
    """Return a view whose camera matrix has ``matrix`` in its upper left corner."""
    fx, skew, low, fy = matrix
    return PinholeView(
        gray=np.zeros(gray_size, dtype=np.float32),
        color=np.zeros(color_size, dtype=np.uint8),
        is_valid=np.ones((4, 6), dtype=np.bool_),
        matrix=np.array([[fx, skew, 2.5], [low, fy, 1.5], [0.0, 0.0, 1.0]]),
        rotation=np.eye(3),
        translation=np.ones(translation_size),
    )


def test_pinhole_views_reject_arrays_and_matrices_that_do_not_fit() -> None:
    for sizes in (((4, 5), (4, 6, 3)), ((4, 6), (4, 6, 1))):
        with pytest.raises(ValueError, match="Invalid images"):
            _ = _pinhole(*sizes)
    for matrix in (
        (0.0, 0.0, 0.0, 5.0),
        (5.0, 0.1, 0.0, 5.0),
        (5.0, 0.0, 0.1, 5.0),
        (5.0, 0.0, 0.0, -5.0),
    ):
        with pytest.raises(ValueError, match="Invalid camera matrix"):
            _ = _pinhole(matrix=matrix)
    with pytest.raises(ValueError, match="Invalid pose"):
        _ = _pinhole(translation_size=2)


def test_scaling_takes_factors_up_to_one() -> None:
    view = _pinhole()
    assert view.scaled(1.0) is view
    smallest = view.scaled(0.01)
    assert (smallest.height, smallest.width) == (1, 1)
    for factor in (0.0, 1.01):
        with pytest.raises(ValueError, match="Invalid factor"):
            _ = view.scaled(factor)
        with pytest.raises(ValueError, match="Invalid minimum validity"):
            _ = view.scaled(0.5, minimum_validity=factor)
