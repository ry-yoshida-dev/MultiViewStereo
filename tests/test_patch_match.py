from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
import torch

from multi_view_stereo import (
    DepthMap,
    KernelBackend,
    MatchingCost,
    PatchMatchParameters,
    PatchMatchStereo,
    PinholeUndistorter,
    PinholeView,
    PropagationPattern,
    ReferenceFrame,
    ViewWeighting,
)
from multi_view_stereo.patch_match import (
    MetalPhotometricKernel,
    PatchCost,
    PhotometricKernel,
    PlaneState,
    TensorPhotometricKernel,
    ViewAggregator,
)

from .textured_scene import TexturedScene

_CPU = torch.device("cpu")
_IS_MPS = torch.backends.mps.is_available()


def _setup(
    width: int = 64, height: int = 48
) -> tuple[list[PinholeView], list[np.ndarray[tuple[int, ...], np.dtype[np.float64]]]]:
    generator = TexturedScene(
        view_count=5, width=width, height=height, focal=width * 0.95
    )
    scene, truths = generator.scene()
    return [PinholeUndistorter().undistort(view) for view in scene.views], truths


def _frame(
    views: list[PinholeView],
    device: torch.device = _CPU,
    depths: list[DepthMap] | None = None,
) -> ReferenceFrame:
    # The scene's depths lie within (4.2, 22.4).
    return ReferenceFrame.from_views(
        views, 2, np.array([1, 3, 0, 4]), (3.0, 25.0), device, depths
    )


def _true_normals(
    view: PinholeView, depth: torch.Tensor, indices: torch.Tensor, rays: torch.Tensor
) -> torch.Tensor:
    # Camera-frame normals of the ground plane and the unit sphere on it.
    rotation = torch.tensor(view.rotation, dtype=torch.float32)
    translation = torch.tensor(view.translation, dtype=torch.float32)
    world = (depth[indices, None] * rays - translation) @ rotation
    sphere = world - torch.tensor([0.0, 0.0, 1.0])
    is_sphere = torch.abs(torch.sqrt(torch.sum(sphere**2, dim=1)) - 1.0) < 1e-3
    normals = torch.where(is_sphere[:, None], sphere, torch.tensor([0.0, 0.0, 1.0]))
    return torch.nn.functional.normalize(normals @ rotation.T, dim=1)


def _relative_errors(
    depth_map: DepthMap, truth: np.ndarray[tuple[int, ...], np.dtype[np.float64]]
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
    is_seen = truth > 0.0
    return np.asarray(
        np.abs(depth_map.depth[is_seen] - truth[is_seen]) / truth[is_seen],
        dtype=np.float64,
    )


def test_window_offsets_put_the_center_first() -> None:
    offsets = PatchMatchParameters().window_offsets
    assert offsets[0] == (0, 0)
    assert len(offsets) == 37
    assert len(set(offsets)) == 37
    assert max(max(abs(row), abs(column)) for row, column in offsets) == 5


@pytest.mark.parametrize(
    "build",
    [
        lambda: PatchMatchParameters(window_radius=0),
        lambda: PatchMatchParameters(intensity_width=0.0),
        lambda: PatchMatchParameters(minimum_variance=-1.0),
        lambda: PatchMatchParameters(geometric_iterations=-1),
        lambda: PatchMatchParameters(good_threshold=1.3),
        lambda: PatchMatchParameters(spatial_width=math.inf),
    ],
)
def test_parameters_reject_out_of_range_settings(
    build: Callable[[], PatchMatchParameters],
) -> None:
    with pytest.raises(ValueError, match="Invalid"):
        _ = build()


@pytest.mark.parametrize("pattern", list(PropagationPattern))
def test_propagation_regions_sample_the_other_color(
    pattern: PropagationPattern,
) -> None:
    regions = pattern.regions()
    assert regions
    for region in regions:
        for row, column in region:
            assert (row + column) % 2 == 1


@pytest.mark.parametrize("cost", list(MatchingCost))
def test_patch_weights_sum_to_one(cost: MatchingCost) -> None:
    offsets = torch.tensor(PatchMatchParameters().window_offsets, dtype=torch.float32)
    reference = torch.rand(
        (7, len(offsets)), generator=torch.Generator().manual_seed(0)
    )
    weights = cost.weights(reference, offsets, 5.0, 0.2)
    torch.testing.assert_close(torch.sum(weights, dim=1), torch.ones(7))
    assert bool(torch.all(weights >= 0.0))


def test_the_true_plane_costs_least() -> None:
    views, truths = _setup()
    frame = _frame(views)
    cost = PatchCost(frame, PatchMatchParameters(kernel_backend=KernelBackend.TENSOR))
    truth = torch.tensor(truths[2].reshape(-1), dtype=torch.float32)
    indices = torch.nonzero(truth > 0.0)[:, 0]
    normals = _true_normals(views[2], truth, indices, cost.rays[indices])
    patches = cost.reference_patches(indices)
    true_costs, _ = cost.view_costs(indices, truth[indices], normals, patches)
    wrong_costs, _ = cost.view_costs(indices, truth[indices] * 1.1, normals, patches)
    # Where every source sees the patch, the true plane matches better.
    is_defined = torch.all(true_costs < 2.0, dim=0)
    assert float(torch.mean(is_defined.float())) > 0.5
    is_better = torch.mean(true_costs, dim=0) < torch.mean(wrong_costs, dim=0)
    assert float(torch.mean(is_better[is_defined].float())) > 0.95


def test_the_kernels_agree_with_a_double_precision_evaluation() -> None:
    views, _ = _setup()
    frame = _frame(views)
    cost = PatchCost(frame, PatchMatchParameters(kernel_backend=KernelBackend.TENSOR))
    generator = torch.Generator().manual_seed(0)
    indices = torch.arange(0, frame.height * frame.width, 3)
    depths = 4.0 + 4.0 * torch.rand(len(indices), generator=generator)
    normals = torch.nn.functional.normalize(
        torch.tensor([0.0, 0.0, -1.0])
        + 0.3 * torch.randn((len(indices), 3), generator=generator),
        dim=1,
    )
    normals = torch.where(
        torch.sum(normals * cost.rays[indices], dim=1, keepdim=True) < 0.0,
        normals,
        -normals,
    )
    reference, weights = cost.reference_patches(indices)
    points = depths[:, None] * cost.rays[indices]
    planes = (
        normals / -torch.sum(normals * points, dim=1, keepdim=True)
    ) @ frame.inverse_matrix

    def evaluate(
        kernel: PhotometricKernel, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        def move(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.to(device=device, dtype=dtype)

        costs = kernel.costs(
            move(frame.sources),
            move(cost.transfers),
            move(cost.epipoles),
            move(cost.pixels[indices]),
            move(planes),
            move(cost.offsets),
            move(reference),
            move(weights),
            1e-5,
        )
        return costs.cpu().double()

    expected = evaluate(TensorPhotometricKernel(), _CPU, torch.float64)
    kernels: list[tuple[PhotometricKernel, torch.device]] = [
        (TensorPhotometricKernel(), _CPU)
    ]
    if _IS_MPS:
        kernels.append((MetalPhotometricKernel(), torch.device("mps")))
    for kernel, device in kernels:
        costs = evaluate(kernel, device, torch.float32)
        torch.testing.assert_close(costs, expected, atol=1e-3, rtol=0.0)


def test_metal_is_refused_off_mps() -> None:
    with pytest.raises(ValueError, match="METAL"):
        _ = KernelBackend.METAL.build(_CPU)
    assert isinstance(KernelBackend.AUTO.build(_CPU), TensorPhotometricKernel)


def test_best_k_averages_the_lowest_view_costs() -> None:
    aggregator = ViewAggregator(
        PatchMatchParameters(view_weighting=ViewWeighting.BEST_K, best_view_count=2)
    )
    photometric = torch.tensor([[[0.1], [0.5], [0.3], [2.0]]])
    assert aggregator.weights(photometric, 0) is None
    torch.testing.assert_close(
        aggregator.aggregate(photometric, None, None), torch.tensor([[0.2]])
    )


def test_multi_hypothesis_weighting_drops_views_without_good_votes() -> None:
    aggregator = ViewAggregator(PatchMatchParameters())
    # Nine candidates of one pixel in three views: the last view never matches.
    photometric = torch.tensor([[[0.1], [0.2], [1.9]]]).repeat(9, 1, 1)
    weights = aggregator.weights(photometric, 0)
    assert weights is not None
    assert float(weights[0, 0]) > 0.0
    assert float(weights[1, 0]) > 0.0
    assert float(weights[2, 0]) == 0.0
    costs = aggregator.aggregate(photometric, None, weights)
    assert float(costs[0, 0]) < 0.2


@pytest.mark.parametrize("weighting", list(ViewWeighting))
def test_patch_match_recovers_the_depths(weighting: ViewWeighting) -> None:
    views, truths = _setup()
    parameters = PatchMatchParameters(view_weighting=weighting)
    depth_map = PatchMatchStereo(parameters).estimate(_frame(views), 3)
    errors = _relative_errors(depth_map, truths[2])
    assert np.median(errors) < 0.01
    assert np.mean(errors < 0.02) > 0.6


def test_geometric_consistency_keeps_consistent_depths() -> None:
    views, truths = _setup()
    stereo = PatchMatchStereo()
    sources = [1, 3, 0, 4]
    depths = [
        DepthMap(
            depth=truths[index].astype(np.float32),
            normal=np.tile(
                np.array([0.0, 0.0, -1.0], dtype=np.float32), (*truths[index].shape, 1)
            ),
            cost=np.zeros(truths[index].shape, dtype=np.float32),
        )
        for index in sources
    ]
    photometric = stereo.estimate(_frame(views), 3)
    geometric = stereo.estimate(
        _frame(views, depths=depths), 2, initial=photometric, seed=1
    )
    before = _relative_errors(photometric, truths[2])
    after = _relative_errors(geometric, truths[2])
    assert np.median(after) <= np.median(before) * 1.1
    assert np.mean(after < 0.02) >= np.mean(before < 0.02)


def _flat_maps(
    depths: list[np.ndarray[tuple[int, ...], np.dtype[np.float64]]],
) -> list[DepthMap]:
    # Depth maps with normals along the optical axis and no costs.
    return [
        DepthMap(
            depth=depth.astype(np.float32),
            normal=np.tile(
                np.array([0.0, 0.0, -1.0], dtype=np.float32), (*depth.shape, 1)
            ),
            cost=np.zeros(depth.shape, dtype=np.float32),
        )
        for depth in depths
    ]


def _geometric_costs(frame: ReferenceFrame, depth: torch.Tensor) -> torch.Tensor:
    # Reprojection errors of fronto-parallel hypotheses at every pixel, (S, H W).
    cost = PatchCost(frame, PatchMatchParameters())
    indices = torch.arange(frame.height * frame.width, device=frame.device)
    normals = torch.tensor([[0.0, 0.0, -1.0]]).expand(len(indices), 3)
    _, geometric = cost.view_costs(
        indices, depth, normals, cost.reference_patches(indices)
    )
    assert geometric is not None
    return geometric


def test_true_depths_reproject_onto_their_pixels() -> None:
    views, truths = _setup()
    maps = _flat_maps([truths[index] for index in (1, 3, 0, 4)])
    frame = _frame(views, depths=maps)
    truth = torch.tensor(truths[2].reshape(-1), dtype=torch.float32)
    is_seen = truth > 0.0
    depth = torch.where(is_seen, truth, 10.0)
    true_errors = _geometric_costs(frame, depth)[:, is_seen]
    wrong_errors = _geometric_costs(frame, depth * 1.01)[:, is_seen]
    # The scene is slanted to every source, whose samples lie between its pixels.
    assert float(torch.max(torch.median(true_errors, dim=1).values)) < 0.02
    assert float(torch.min(torch.median(wrong_errors, dim=1).values)) > 0.05


def test_source_depths_do_not_blend_across_an_edge() -> None:
    matrix = np.array([[20.0, 0.0, 7.5], [0.0, 20.0, 7.5], [0.0, 0.0, 1.0]])
    # The source lies to the right, by 0.49 pixels of disparity at depth 2.
    views = [
        PinholeView(
            gray=np.zeros((16, 16), dtype=np.float32),
            color=np.zeros((16, 16, 3), dtype=np.uint8),
            is_valid=np.ones((16, 16), dtype=np.bool_),
            matrix=matrix,
            rotation=np.eye(3),
            translation=np.array([-offset, 0.0, 0.0]),
        )
        for offset in (0.0, 0.049)
    ]
    source_depth = np.full((16, 16), 2.0)
    source_depth[:, 8:] = 4.0
    frame = ReferenceFrame.from_views(
        views, 0, np.array([1]), (1.0, 5.0), _CPU, _flat_maps([source_depth])
    )
    errors = _geometric_costs(frame, torch.full((256,), 2.0)).reshape(16, 16)
    # Column 8 maps to 7.51, nearest to the far side; column 7 maps to 6.51.
    torch.testing.assert_close(errors[:, 1:8], torch.zeros(16, 7), atol=1e-4, rtol=0.0)
    torch.testing.assert_close(
        errors[:, 8], torch.full((16,), 0.245), atol=1e-3, rtol=0.0
    )


def test_estimation_rejects_depths_that_do_not_fit_the_reference() -> None:
    views, truths = _setup(32, 24)
    for depth_range in ((25.0, 3.0), (0.0, 3.0), (math.nan, math.nan)):
        with pytest.raises(ValueError, match="Invalid depth range"):
            _ = ReferenceFrame.from_views(views, 2, np.array([1]), depth_range, _CPU)
    with pytest.raises(ValueError, match="Invalid initial depth map"):
        _ = PatchMatchStereo().estimate(
            _frame(views), 1, initial=_flat_maps([truths[2].T])[0]
        )


def test_the_seed_makes_runs_repeatable() -> None:
    views, _ = _setup(32, 24)
    stereo = PatchMatchStereo()
    first = stereo.estimate(_frame(views), 1, seed=3)
    second = stereo.estimate(_frame(views), 1, seed=3)
    np.testing.assert_array_equal(first.depth, second.depth)


def test_border_samples_weigh_nothing() -> None:
    views, _ = _setup(32, 24)
    cost = PatchCost(_frame(views), PatchMatchParameters())
    _, weights = cost.reference_patches(torch.tensor([0]))
    offsets = cost.offsets
    is_outside = (offsets[:, 0] < 0) | (offsets[:, 1] < 0)
    assert float(torch.max(weights[0, is_outside])) == 0.0
    torch.testing.assert_close(torch.sum(weights[0]), torch.tensor(1.0))


def test_source_groups_do_not_change_the_tensor_costs() -> None:
    views, _ = _setup(32, 24)
    frame = _frame(views)
    cost = PatchCost(frame, PatchMatchParameters(kernel_backend=KernelBackend.TENSOR))
    indices = torch.arange(frame.height * frame.width)
    depths = torch.full((len(indices),), 6.0)
    normals = torch.tensor([[0.0, 0.0, -1.0]]).expand(len(indices), 3)
    reference, weights = cost.reference_patches(indices)
    planes = (
        normals / -torch.sum(normals * depths[:, None] * cost.rays, dim=1, keepdim=True)
    ) @ frame.inverse_matrix
    arguments = (
        frame.sources,
        cost.transfers,
        cost.epipoles,
        cost.pixels,
        planes,
        cost.offsets,
        reference,
        weights,
    )
    whole = TensorPhotometricKernel().costs(*arguments, 1e-5)
    grouped = TensorPhotometricKernel(max_sample_count=1).costs(*arguments, 1e-5)
    torch.testing.assert_close(grouped, whole)


def test_the_chunk_size_does_not_change_the_result() -> None:
    views, _ = _setup(32, 24)
    small = PatchMatchStereo(PatchMatchParameters(pixel_chunk_size=50)).estimate(
        _frame(views), 2
    )
    large = PatchMatchStereo().estimate(_frame(views), 2)
    np.testing.assert_allclose(small.depth, large.depth, rtol=1e-5)
    uncached = PatchMatchStereo(PatchMatchParameters(cached_patch_samples=0)).estimate(
        _frame(views), 2
    )
    np.testing.assert_allclose(uncached.depth, large.depth, rtol=1e-5)


def test_a_reference_needs_sources_and_a_depth_range() -> None:
    views, _ = _setup()
    some = np.array([1])
    with pytest.raises(ValueError, match="has none"):
        _ = ReferenceFrame.from_views(
            views, 0, np.empty(0, dtype=np.int64), (1.0, 2.0), _CPU
        )
    for near, far in ((0.0, 2.0), (2.0, 1.0), (1.0, math.inf)):
        with pytest.raises(ValueError, match="Invalid depth range"):
            _ = ReferenceFrame.from_views(views, 0, some, (near, far), _CPU)
    with pytest.raises(ValueError, match="one depth map per source"):
        _ = ReferenceFrame.from_views(views, 0, some, (1.0, 2.0), _CPU, [])
    frame = ReferenceFrame.from_views(views, 0, some, (1.0, 1.0), _CPU)
    assert frame.source_count == 1
    with pytest.raises(ValueError, match="first iteration"):
        _ = PatchMatchStereo().estimate(frame, 1, first_iteration=-1)


def test_geometric_errors_do_not_depend_on_the_unit_of_length() -> None:
    views, truths = _setup()
    maps = _flat_maps([truths[index] for index in (1, 3, 0, 4)])
    depth = torch.tensor(truths[2].reshape(-1), dtype=torch.float32)
    is_seen = depth > 0.0
    depth = torch.where(is_seen, depth, 10.0) * 1.003
    scale = 0.01
    small_views = [
        replace(view, translation=view.translation * scale) for view in views
    ]
    small_maps = [replace(item, depth=item.depth * scale) for item in maps]
    expected = _geometric_costs(_frame(views, depths=maps), depth)
    small = _geometric_costs(_frame(small_views, depths=small_maps), depth * scale)
    torch.testing.assert_close(
        torch.median(small[:, is_seen], dim=1).values,
        torch.median(expected[:, is_seen], dim=1).values,
        rtol=0.02,
        atol=1e-3,
    )


def test_random_planes_spread_evenly_in_disparity_and_face_the_camera() -> None:
    views, _ = _setup()
    frame = _frame(views)
    cost = PatchCost(frame, PatchMatchParameters())
    state = PlaneState.start(frame, cost, None, seed=0)
    near, far = frame.depth_range
    fractions = (1.0 / state.depth - 1.0 / far) / (1.0 / near - 1.0 / far)
    assert -1e-5 <= float(torch.min(fractions)) < 0.01
    assert 0.99 < float(torch.max(fractions)) <= 1.0 + 1e-5
    assert float(torch.mean(fractions)) == pytest.approx(0.5, abs=0.02)
    assert bool(torch.all(torch.sum(state.normal * cost.rays, dim=1) <= 0.0))
