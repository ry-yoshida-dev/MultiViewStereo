from __future__ import annotations

import numpy as np
from camera_parameter import (
    PinholeCameraModel,
    PixelOrigin,
    RadialTangentialCameraModel,
    SingleCameraParameter,
    SingleIntrinsic,
)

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
