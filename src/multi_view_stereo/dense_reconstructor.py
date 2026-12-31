from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from camera_parameter import CameraModel
from rotation import SingleRotation

from .depth_map import DepthMap
from .fusion import DepthMapFuser
from .patch_match import PatchMatchStereo, ReferenceFrame
from .reconstruction_parameters import ReconstructionParameters
from .reconstruction_result import ReconstructionResult
from .scene import StereoScene


@dataclass(frozen=True)
class DenseReconstructor:
    """
    Reconstruct a dense point cloud from calibrated images.

    The images are rendered by pinhole cameras and scaled; each view gets its
    source views and depth range; PatchMatch estimates every depth map from
    the photometric costs, then again with the geometric consistency of the
    others, starting from its first result, as ACMM does (Xu and Tao, 2019);
    and the depth maps are fused where views agree. A view without source
    views or a depth range gets an empty depth map.

    Parameters
    ----------
    parameters : ReconstructionParameters, optional
        Settings of every stage.
    """

    parameters: ReconstructionParameters = field(
        default_factory=ReconstructionParameters
    )

    def reconstruct[M: CameraModel, S: SingleRotation](
        self,
        scene: StereoScene[M, S],
        progress: Callable[[int, int], None] | None = None,
    ) -> ReconstructionResult:
        """
        Return the depth maps and fused points of ``scene``.

        Parameters
        ----------
        scene : StereoScene[M, S]
            Calibrated images with sparse points or depth ranges.
        progress : Callable[[int, int], None] | None, optional
            Called with the finished and total steps after every depth map
            estimate and after the fusion, one step each.

        Raises
        ------
        ValueError
            If the scene has neither sparse points nor depth ranges.
        """
        parameters = self.parameters
        device = parameters.device.resolve()
        views = [
            parameters.undistorter.undistort(view).scaled(parameters.image_scale)
            for view in scene.views
        ]
        if scene.depth_ranges is not None:
            depth_ranges = np.asarray(scene.depth_ranges)
        elif scene.sparse is not None:
            depth_ranges = parameters.depth_range_estimator.estimate(
                views, scene.sparse
            )
        else:
            raise ValueError("Invalid scene: give sparse points or depth ranges.")
        source_views = parameters.source_selector.select(
            views, scene.sparse, depth_ranges
        )
        stereo = PatchMatchStereo(parameters.patch_match)
        patch_match = parameters.patch_match
        count = len(views)
        rounds = (
            parameters.geometric_rounds if patch_match.geometric_iterations > 0 else 0
        )
        total = count * (1 + rounds) + 1
        finished = 0

        def advance() -> None:
            nonlocal finished
            finished += 1
            if progress is not None:
                progress(finished, total)

        def estimate(
            index: int,
            iterations: int,
            previous: list[DepthMap] | None,
            seed: int,
            first_iteration: int,
        ) -> DepthMap:
            depth_map = solve(index, iterations, previous, seed, first_iteration)
            advance()
            return depth_map

        def solve(
            index: int,
            iterations: int,
            previous: list[DepthMap] | None,
            seed: int,
            first_iteration: int,
        ) -> DepthMap:
            sources = source_views.get_sources(index)
            near, far = depth_ranges.item(index, 0), depth_ranges.item(index, 1)
            if len(sources) == 0 or not math.isfinite(near):
                # A view that shares no points with another, or whose depths
                # are unbounded, has no depth.
                shape = (views[index].height, views[index].width)
                return DepthMap(
                    depth=np.zeros(shape, dtype=np.float32),
                    normal=np.zeros((*shape, 3), dtype=np.float32),
                    cost=np.zeros(shape, dtype=np.float32),
                )
            frame = ReferenceFrame.from_views(
                views,
                index,
                sources,
                (near, far),
                device,
                None
                if previous is None
                else [previous[int(sources.item(k))] for k in range(len(sources))],
            )
            return stereo.estimate(
                frame,
                iterations,
                initial=None if previous is None else previous[index],
                seed=seed,
                first_iteration=first_iteration,
            )

        depth_maps = [
            estimate(
                index,
                patch_match.photometric_iterations,
                None,
                patch_match.seed + index,
                0,
            )
            for index in range(count)
        ]
        if rounds > 0:
            first = (
                patch_match.photometric_iterations
                if parameters.is_schedule_resumed
                else 0
            )
            for geometric_round in range(rounds):
                previous = depth_maps
                depth_maps = [
                    estimate(
                        index,
                        patch_match.geometric_iterations,
                        previous,
                        patch_match.seed + (1 + geometric_round) * count + index,
                        first,
                    )
                    for index in range(count)
                ]
        point_cloud = DepthMapFuser(parameters.fusion).fuse(
            views, depth_maps, source_views
        )
        advance()
        return ReconstructionResult(
            views=views,
            source_views=source_views,
            depth_maps=depth_maps,
            point_cloud=point_cloud,
        )
