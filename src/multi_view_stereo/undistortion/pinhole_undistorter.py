from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float32Array, FloatArray
from camera_parameter import (
    CameraModel,
    PinholeCameraModel,
    PixelOrigin,
    SingleIntrinsic,
)
from rotation import SingleRotation

from ..scene import StereoView
from .pinhole_view import PinholeView


@dataclass(frozen=True)
class PinholeUndistorter:
    """
    Render images of any camera model as seen by a pinhole camera.

    The pinhole camera keeps the image size, the focal lengths, and the
    principal point of the original model, with zero skew; every pixel of it
    is unprojected to a ray and projected with the original model, and the
    image is sampled there bilinearly, as COLMAP's undistorter does. Pixels
    whose rays the original image does not see are marked invalid. A pinhole
    camera without skew is passed through without resampling. Matching uses
    the luminance of the colors.

    Parameters
    ----------
    luminance_weights : tuple[float, float, float], default (0.299, 0.587, 0.114)
        Weights of red, green, and blue in the luminance, ITU-R BT.601's by
        default; they are normalized to sum to one.

    Raises
    ------
    ValueError
        If a weight is negative or not finite, or they sum to zero.
    """

    luminance_weights: tuple[float, float, float] = (0.299, 0.587, 0.114)

    def __post_init__(self) -> None:
        """Validate the luminance weights."""
        weights = self.luminance_weights
        if not all(
            math.isfinite(weight) and weight >= 0.0 for weight in weights
        ) or not (sum(weights) > 0.0):
            raise ValueError(
                f"Invalid luminance weights: must be finite, not negative, and not all zero, got {weights}."
            )

    def undistort[M: CameraModel, S: SingleRotation](
        self, view: StereoView[M, S]
    ) -> PinholeView:
        """
        Return the pinhole rendering of ``view``.

        Parameters
        ----------
        view : StereoView[M, S]
            An image with its camera.
        """
        intrinsic = view.camera.intrinsic.with_pixel_origin(PixelOrigin.CENTER)
        model = intrinsic.camera_model
        color = self._color(view)
        fx, fy = float(model.fx), float(model.fy)
        cx, cy = float(model.cx), float(model.cy)
        matrix = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
        extrinsic = view.camera.extrinsic
        if isinstance(model, PinholeCameraModel) and float(model.skew) == 0.0:
            is_valid: BoolArray = np.ones(color.shape[:2], dtype=np.bool_)
            resampled = color
        else:
            target = SingleIntrinsic(
                camera_model=PinholeCameraModel.create(fx=fx, fy=fy, cx=cx, cy=cy),
                image_size=intrinsic.image_size,
                pixel_origin=PixelOrigin.CENTER,
            )
            pixels, is_valid = target.sampling_map(intrinsic)
            resampled = self._bilinear(color, pixels)
            resampled[~is_valid] = 0.0
        luminance = np.array(self.luminance_weights, dtype=np.float32)
        gray = np.asarray(
            resampled @ (luminance / np.sum(luminance)) / 255.0, dtype=np.float32
        )
        return PinholeView(
            gray=gray,
            color=np.clip(np.round(resampled), 0, 255).astype(np.uint8),
            is_valid=is_valid,
            matrix=matrix,
            rotation=np.asarray(extrinsic.rotation_matrix, dtype=np.float64),
            translation=np.asarray(extrinsic.translation, dtype=np.float64),
        )

    @staticmethod
    def _color[M: CameraModel, S: SingleRotation](
        view: StereoView[M, S],
    ) -> Float32Array:
        # The image as (H, W, 3) floats in [0, 255].
        image = view.image
        values = image.astype(np.float32)
        if np.issubdtype(image.dtype, np.floating):
            values = values * 255.0
        if values.ndim == 2:
            values = np.repeat(values[..., np.newaxis], 3, axis=2)
        return values

    @staticmethod
    def _bilinear(image: Float32Array, pixels: FloatArray) -> Float32Array:
        # Sample (H, W, 3) at (h, w, 2) pixel coordinates with the origin at the
        # center of the top-left pixel, clamping at the border.
        height = len(image)
        width = int(np.size(image, 1))
        coordinates = np.asarray(pixels, dtype=np.float64)
        u = np.clip(coordinates[..., 0], 0.0, width - 1.0)
        v = np.clip(coordinates[..., 1], 0.0, height - 1.0)
        u0 = (
            np.minimum(np.floor(u).astype(np.intp), width - 2)
            if width > 1
            else np.zeros(u.shape, np.intp)
        )
        v0 = (
            np.minimum(np.floor(v).astype(np.intp), height - 2)
            if height > 1
            else np.zeros(v.shape, np.intp)
        )
        u1 = np.minimum(u0 + 1, width - 1)
        v1 = np.minimum(v0 + 1, height - 1)
        a = (u - u0)[..., np.newaxis].astype(np.float32)
        b = (v - v0)[..., np.newaxis].astype(np.float32)
        top = image[v0, u0] * (1.0 - a) + image[v0, u1] * a
        bottom = image[v1, u0] * (1.0 - a) + image[v1, u1] * a
        return np.asarray(top * (1.0 - b) + bottom * b, dtype=np.float32)
