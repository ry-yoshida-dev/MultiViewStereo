from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import NumericArray
from camera_parameter import CameraModel, SingleCameraParameter
from rotation import SingleRotation


@dataclass(frozen=True, eq=False)
class StereoView[M: CameraModel, S: SingleRotation]:
    """
    One image with its calibrated camera.

    Parameters
    ----------
    image : NumericArray
        Gray image with shape (H, W) or color image with shape (H, W, 3), as
        unsigned 8-bit values or floats in [0, 1]. It is stored read-only.
    camera : SingleCameraParameter[M, S]
        Intrinsics of any camera model, whose image size is (W, H), and the
        world-to-camera pose.

    Raises
    ------
    ValueError
        If the image is not (H, W) or (H, W, 3), its size differs from the
        camera's, it is neither unsigned 8-bit nor floating point, or its
        floats are not finite within [0, 1].
    """

    image: NumericArray
    camera: SingleCameraParameter[M, S]

    def __post_init__(self) -> None:
        """Validate the image against the camera and store it read-only."""
        image = np.array(self.image, copy=True)
        if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3):
            raise ValueError(
                f"Invalid image: must have shape (H, W) or (H, W, 3), got {image.shape}."
            )
        intrinsic = self.camera.intrinsic
        expected = (int(intrinsic.height), int(intrinsic.width))
        if image.shape[:2] != expected:
            raise ValueError(
                f"Invalid image: its size {image.shape[:2]} must be the camera's {expected}."
            )
        if np.issubdtype(image.dtype, np.floating):
            if not np.all(np.isfinite(image) & (image >= 0.0) & (image <= 1.0)):
                raise ValueError("Invalid image: floats must be finite within [0, 1].")
        elif image.dtype != np.uint8:
            raise ValueError(
                f"Invalid image: must be unsigned 8-bit or floating point, got {image.dtype}."
            )
        image.setflags(write=False)
        object.__setattr__(self, "image", image)

    @property
    def height(self) -> int:
        """Return the image height H."""
        return len(self.image)

    @property
    def width(self) -> int:
        """Return the image width W."""
        return int(np.size(self.image, 1))
