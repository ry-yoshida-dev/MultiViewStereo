from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from array_type import BoolArray, Float32Array, Float64Array, UInt8Array
from torch.nn import functional


@dataclass(frozen=True, eq=False)
class PinholeView:
    """
    An image rendered by a distortion-free pinhole camera, as dense matching needs.

    Pixel coordinates have their origin at the center of the top-left pixel,
    as in OpenCV, so pixel ``(u, v)`` is column ``u`` and row ``v``.

    Parameters
    ----------
    gray : Float32Array
        Luminance in [0, 1] with shape (H, W).
    color : UInt8Array
        Color with shape (H, W, 3); gray images repeat their luminance.
    is_valid : BoolArray
        Whether each pixel saw the original image, (H, W).
    matrix : Float64Array
        Pinhole camera matrix K with shape (3, 3) and zero skew.
    rotation : Float64Array
        World-to-camera rotation R with shape (3, 3).
    translation : Float64Array
        World-to-camera translation t with shape (3,): ``x_camera = R x + t``.

    Raises
    ------
    ValueError
        If the arrays disagree in size or the camera matrix is not a pinhole one.
    """

    gray: Float32Array
    color: UInt8Array
    is_valid: BoolArray
    matrix: Float64Array
    rotation: Float64Array
    translation: Float64Array

    def __post_init__(self) -> None:
        """Validate the shapes and store read-only copies."""
        gray = np.array(self.gray, dtype=np.float32, copy=True)
        color = np.array(self.color, dtype=np.uint8, copy=True)
        is_valid = np.array(self.is_valid, dtype=np.bool_, copy=True)
        matrix = np.array(self.matrix, dtype=np.float64, copy=True)
        rotation = np.array(self.rotation, dtype=np.float64, copy=True)
        translation = np.array(self.translation, dtype=np.float64, copy=True)
        if (
            gray.ndim != 2
            or color.shape != (*gray.shape, 3)
            or is_valid.shape != gray.shape
        ):
            raise ValueError(
                "Invalid images: gray (H, W), color (H, W, 3), and validity (H, W) must "
                + f"agree, got {gray.shape}, {color.shape}, {is_valid.shape}."
            )
        if (
            matrix.shape != (3, 3)
            or matrix[0, 1] != 0.0
            or not np.array_equal(matrix[2:3], [[0.0, 0.0, 1.0]])
            or matrix[1, 0] != 0.0
            or matrix[0, 0] <= 0.0
            or matrix[1, 1] <= 0.0
        ):
            raise ValueError(
                "Invalid camera matrix: must be a pinhole matrix without skew."
            )
        if rotation.shape != (3, 3) or translation.shape != (3,):
            raise ValueError("Invalid pose: rotation (3, 3) and translation (3,).")
        for array in (gray, color, is_valid, matrix, rotation, translation):
            array.setflags(write=False)
        object.__setattr__(self, "gray", gray)
        object.__setattr__(self, "color", color)
        object.__setattr__(self, "is_valid", is_valid)
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)

    @property
    def height(self) -> int:
        """Return the image height H."""
        return len(self.gray)

    @property
    def width(self) -> int:
        """Return the image width W."""
        return int(np.size(self.gray, 1))

    @property
    def center(self) -> Float64Array:
        """Return the camera center in world coordinates, (3,)."""
        return -self.rotation.T @ self.translation

    def scaled(self, factor: float, minimum_validity: float = 0.999) -> PinholeView:
        """
        Return the view resampled by ``factor``, with its camera matrix scaled.

        Downsampling filters the image as it resamples, which keeps it free of
        aliasing; the pixel centers map as
        ``u' = factor (u + 0.5) - 0.5``.

        Parameters
        ----------
        factor : float
            Scale in (0, 1]; 1 returns the view itself.
        minimum_validity : float, default 0.999
            Fraction of the filtered footprint of a scaled pixel that must be
            valid for it to be valid. Its gray and color average the valid
            pixels of the footprint only.

        Raises
        ------
        ValueError
            If the factor or the minimum validity is not in (0, 1].
        """
        if not 0.0 < factor <= 1.0:
            raise ValueError(f"Invalid factor: must lie in (0, 1], got {factor}.")
        if not 0.0 < minimum_validity <= 1.0:
            raise ValueError(
                f"Invalid minimum validity: must lie in (0, 1], got {minimum_validity}."
            )
        if factor == 1.0:
            return self
        height = max(1, round(self.height * factor))
        width = max(1, round(self.width * factor))
        x_factor, y_factor = width / self.width, height / self.height
        weights = self.is_valid.astype(np.float32)[..., np.newaxis]
        validity = _area_resample(weights, height, width)
        divisor = np.where(validity > 0.0, validity, np.float32(1.0))
        gray = (
            _area_resample(self.gray[..., np.newaxis] * weights, height, width)
            / divisor
        )
        color = _area_resample(self.color * weights, height, width) / divisor
        matrix = self.matrix.copy()
        matrix[0, 0] *= x_factor
        matrix[1, 1] *= y_factor
        matrix[0, 2] = x_factor * (matrix[0, 2] + 0.5) - 0.5
        matrix[1, 2] = y_factor * (matrix[1, 2] + 0.5) - 0.5
        return PinholeView(
            gray=np.asarray(gray[..., 0], dtype=np.float32),
            color=np.clip(np.round(color), 0, 255).astype(np.uint8),
            is_valid=validity[..., 0] >= minimum_validity,
            matrix=matrix,
            rotation=self.rotation,
            translation=self.translation,
        )


def _area_resample(image: Float32Array, height: int, width: int) -> Float32Array:
    # Antialiased bilinear resampling, whose pixel centers map as
    # u' = factor (u + 0.5) - 0.5.
    tensor = torch.tensor(np.asarray(image, dtype=np.float32))
    resized = functional.interpolate(
        tensor.permute(2, 0, 1)[None],
        size=(height, width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    result: Float32Array = resized[0].permute(1, 2, 0).numpy()
    return result
