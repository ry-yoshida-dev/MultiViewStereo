from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from camera_parameter import (
    CameraModel,
    PinholeCameraModel,
    PixelOrigin,
    SingleCameraParameter,
    SingleExtrinsic,
    SingleIntrinsic,
)
from cartesian_axis import CoordinateHandedness
from handedness_rotation import SingleHandedRotation
from rotation import RotationMatrix

from multi_view_stereo import SparseStructure, StereoScene, StereoView


@dataclass(frozen=True)
class TexturedScene:
    """
    A ray-traced scene: a textured ground plane z = 0 and a textured sphere on it.

    Cameras stand on an arc around the sphere and look at it. The texture is
    a sum of sinusoids of the world position at several scales, so every
    surface patch is distinct.
    """

    view_count: int = 6
    width: int = 96
    height: int = 72
    focal: float = 90.0
    radius: float = 1.0
    distance: float = 6.0
    arc: float = math.radians(50.0)
    elevation: float = math.radians(30.0)
    seed: int = 0

    def cameras(self) -> list[tuple[Float64Array, Float64Array]]:
        """Return the world-to-camera rotation and translation of each view."""
        target = np.array([0.0, 0.0, self.radius * 0.6])
        poses: list[tuple[Float64Array, Float64Array]] = []
        for index in range(self.view_count):
            azimuth = -self.arc / 2 + self.arc * index / max(self.view_count - 1, 1)
            center = target + self.distance * np.array(
                [
                    math.cos(self.elevation) * math.sin(azimuth),
                    -math.cos(self.elevation) * math.cos(azimuth),
                    math.sin(self.elevation),
                ]
            )
            forward = target - center
            forward /= np.linalg.norm(forward)
            right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
            right /= np.linalg.norm(right)
            down = np.cross(forward, right)
            rotation = np.stack([right, down, forward])
            poses.append((rotation, -rotation @ center))
        return poses

    def matrix(self) -> Float64Array:
        """Return the camera matrix, the origin at the center of the top-left pixel."""
        return np.array(
            [
                [self.focal, 0.0, (self.width - 1) / 2],
                [0.0, self.focal, (self.height - 1) / 2],
                [0.0, 0.0, 1.0],
            ]
        )

    def texture(self, points: Float64Array) -> Float64Array:
        """Return the intensity in [0, 1] at world points, (P,)."""
        generator = np.random.default_rng(self.seed)
        frequencies = (
            generator.normal(size=(24, 3)) * np.repeat([1.5, 4.0, 9.0], 8)[:, None]
        )
        phases = generator.uniform(0.0, 2.0 * math.pi, 24)
        amplitudes = np.repeat([1.0, 0.6, 0.35], 8)
        values = np.sin(points @ frequencies.T + phases) @ amplitudes
        return np.asarray(0.5 + 0.5 * np.tanh(values / 2.0), dtype=np.float64)

    def render(
        self,
        rotation: Float64Array,
        translation: Float64Array,
        model: CameraModel | None = None,
    ) -> tuple[Float64Array, Float64Array]:
        """
        Return the image and the true depth map of a view.

        The pinhole camera of :meth:`matrix` sees the scene unless another
        camera model, with the origin at the center of the top-left pixel, is
        given.
        """
        columns = np.tile(np.arange(self.width, dtype=np.float64), self.height)
        rows = np.repeat(np.arange(self.height, dtype=np.float64), self.width)
        pixels = np.stack([columns, rows, np.ones(len(rows))], axis=1)
        rays_camera = (
            pixels @ np.linalg.inv(self.matrix()).T
            if model is None
            else model.unproject(pixels[:, :2]).directions
        )
        directions = rays_camera @ rotation
        center = -rotation.T @ translation
        with np.errstate(divide="ignore", invalid="ignore"):
            plane_t = -center.item(2) / directions[:, 2]
        plane_t = np.where(plane_t > 0.0, plane_t, np.inf)
        sphere_center = np.array([0.0, 0.0, self.radius])
        offset = center - sphere_center
        a = np.sum(directions**2, axis=1)
        b = 2.0 * directions @ offset
        c = offset @ offset - self.radius**2
        discriminant = b * b - 4.0 * a * c
        root = np.sqrt(np.maximum(discriminant, 0.0))
        sphere_t = np.where(discriminant >= 0.0, (-b - root) / (2.0 * a), np.inf)
        sphere_t = np.where(sphere_t > 0.0, sphere_t, np.inf)
        t = np.minimum(plane_t, sphere_t)
        points = center + t[:, None] * directions
        image = np.where(np.isfinite(t), self.texture(np.nan_to_num(points)), 0.0)
        depth = np.where(np.isfinite(t), t * rays_camera[:, 2], 0.0)
        shape = (self.height, self.width)
        return image.reshape(shape), depth.reshape(shape)

    def scene(
        self,
    ) -> tuple[StereoScene[PinholeCameraModel, RotationMatrix], list[Float64Array]]:
        """Return the scene with sparse points on its surfaces, and the true depth maps."""
        views: list[StereoView[PinholeCameraModel, RotationMatrix]] = []
        depths: list[Float64Array] = []
        intrinsic = SingleIntrinsic(
            camera_model=PinholeCameraModel.create(
                fx=self.focal,
                fy=self.focal,
                cx=(self.width - 1) / 2,
                cy=(self.height - 1) / 2,
            ),
            image_size=np.array([self.width, self.height]),
            pixel_origin=PixelOrigin.CENTER,
        )
        cameras = self.cameras()
        for rotation, translation in cameras:
            image, depth = self.render(rotation, translation)
            camera = SingleCameraParameter(
                intrinsic=intrinsic,
                extrinsic=SingleExtrinsic(
                    rotation=SingleHandedRotation(
                        rotation=RotationMatrix(value=rotation),
                        coordinate_handedness=CoordinateHandedness.RIGHT,
                    ),
                    translation=translation,
                ),
            )
            views.append(StereoView(image=image, camera=camera))
            depths.append(depth)
        generator = np.random.default_rng(self.seed + 1)
        angles = generator.uniform(0.0, 2.0 * math.pi, (200, 2))
        sphere = np.array([0.0, 0.0, self.radius]) + self.radius * np.stack(
            [
                np.cos(angles[:, 0]) * np.sin(angles[:, 1]),
                np.sin(angles[:, 0]) * np.sin(angles[:, 1]),
                np.cos(angles[:, 1]),
            ],
            axis=1,
        )
        ground = np.column_stack(
            [generator.uniform(-2.5, 2.5, (200, 2)), np.zeros(200)]
        )
        points = np.concatenate([sphere, ground])
        image_indices = np.repeat(np.arange(self.view_count), len(points))
        point_indices = np.tile(np.arange(len(points)), self.view_count)
        sparse = SparseStructure(points, image_indices, point_indices)
        return StereoScene(views=views, sparse=sparse), depths
