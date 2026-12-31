from __future__ import annotations

import numpy as np
import pytest
import torch

from multi_view_stereo import (
    DenseReconstructor,
    Device,
    PatchMatchParameters,
    ReconstructionParameters,
    SparseStructure,
    StereoScene,
)

from .textured_scene import TexturedScene


def test_the_pipeline_reconstructs_the_surfaces() -> None:
    generator = TexturedScene(view_count=5, width=64, height=48, focal=60.0)
    scene, _ = generator.scene()
    parameters = ReconstructionParameters(
        device=Device.CPU,
        patch_match=PatchMatchParameters(
            photometric_iterations=3, geometric_iterations=1
        ),
    )
    steps: list[tuple[int, int]] = []
    result = DenseReconstructor(parameters).reconstruct(
        scene, lambda finished, total: steps.append((finished, total))
    )
    # Five photometric and five geometric estimates, then the fusion.
    assert steps == [(finished, 11) for finished in range(1, 12)]
    assert len(result.depth_maps) == 5
    points = result.point_cloud.points
    assert len(points) > 1000
    on_ground = np.abs(points[:, 2])
    on_sphere = np.abs(
        np.linalg.norm(points - [0.0, 0.0, generator.radius], axis=1) - 1.0
    )
    assert np.median(np.minimum(on_ground, on_sphere)) < 0.01


def test_scaled_images_give_scaled_depth_maps() -> None:
    scene, _ = TexturedScene(view_count=3, width=64, height=48, focal=60.0).scene()
    parameters = ReconstructionParameters(
        device=Device.CPU,
        image_scale=0.5,
        patch_match=PatchMatchParameters(
            photometric_iterations=1, geometric_iterations=0
        ),
    )
    steps: list[tuple[int, int]] = []
    result = DenseReconstructor(parameters).reconstruct(
        scene, lambda finished, total: steps.append((finished, total))
    )
    # Without geometric iterations there is no geometric round.
    assert steps[-1] == (4, 4)
    assert result.depth_maps[0].depth.shape == (24, 32)
    assert result.views[0].width == 32


def test_depth_ranges_stand_in_for_sparse_points() -> None:
    scene, truths = TexturedScene(view_count=5, width=64, height=48, focal=60.0).scene()
    ranges = np.array([[3.0, 25.0]] * 5)
    parameters = ReconstructionParameters(
        device=Device.CPU,
        patch_match=PatchMatchParameters(
            photometric_iterations=3, geometric_iterations=1
        ),
        geometric_rounds=2,
        is_schedule_resumed=True,
    )
    result = DenseReconstructor(parameters).reconstruct(
        StereoScene(views=scene.views, depth_ranges=ranges)
    )
    truth = truths[2]
    is_seen = truth > 0.0
    errors = (
        np.abs(result.depth_maps[2].depth[is_seen] - truth[is_seen]) / truth[is_seen]
    )
    assert np.median(errors) < 0.01


def test_views_without_shared_points_get_empty_depth_maps() -> None:
    scene, _ = TexturedScene(view_count=4, width=48, height=36, focal=45.0).scene()
    assert scene.sparse is not None
    sparse = scene.sparse
    is_kept = np.not_equal(sparse.image_indices, 0)
    alone = StereoScene(
        views=scene.views,
        sparse=SparseStructure(
            sparse.points, sparse.image_indices[is_kept], sparse.point_indices[is_kept]
        ),
    )
    parameters = ReconstructionParameters(
        device=Device.CPU,
        patch_match=PatchMatchParameters(
            photometric_iterations=1, geometric_iterations=1
        ),
    )
    result = DenseReconstructor(parameters).reconstruct(alone)
    assert not result.depth_maps[0].is_valid.any()
    assert len(result.source_views.get_sources(0)) == 0
    assert result.depth_maps[1].is_valid.mean() > 0.9


def test_devices_resolve() -> None:
    assert Device.CPU.resolve() == torch.device("cpu")
    assert Device.AUTO.resolve().type in {"cpu", "cuda", "mps"}
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            _ = Device.CUDA.resolve()
