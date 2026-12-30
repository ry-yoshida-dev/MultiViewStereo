from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..depth_map import DepthMap
from .parameters import PatchMatchParameters
from .patch_cost import PatchCost
from .plane_state import PlaneState
from .reference_frame import ReferenceFrame
from .refinement_draws import RefinementDraws
from .view_aggregator import ViewAggregator

_INFINITE = float("inf")


@dataclass(frozen=True)
class PatchMatchStereo:
    """
    Estimate the depth and normal map of one reference view by PatchMatch.

    Every pixel starts from a random plane, or from a given depth map, and
    each iteration updates the two colors of a checkerboard in turn: a pixel
    takes the best of its own plane and those its neighbors of the other
    color offer, carried to it along their planes, then tries perturbed and
    random variants of its depth and normal, as ACMH does (Xu and Tao, 2019).
    Depths are drawn uniformly in inverse depth within the depth range of the
    reference; random normals face the camera.

    Parameters
    ----------
    parameters : PatchMatchParameters, optional
        PatchMatch settings.
    """

    parameters: PatchMatchParameters = field(default_factory=PatchMatchParameters)

    def estimate(
        self,
        frame: ReferenceFrame,
        iterations: int,
        initial: DepthMap | None = None,
        seed: int = 0,
        first_iteration: int = 0,
    ) -> DepthMap:
        """
        Return the depth map of the reference of ``frame``.

        Parameters
        ----------
        frame : ReferenceFrame
            The reference, its sources, and their depth maps for geometric
            consistency.
        iterations : int
            Iterations of propagation and refinement.
        initial : DepthMap or None, default None
            Planes to start from; pixels without a depth start at random.
        seed : int, default 0
            Seed of the random planes.
        first_iteration : int, default 0
            Index of the first iteration, which sets the perturbation scale
            and the good threshold of view selection; a stage that continues
            from ``initial`` can resume the schedule of the stage before it.

        Raises
        ------
        ValueError
            If the first iteration is negative, or the initial depth map does
            not have the size of the reference.
        """
        if first_iteration < 0:
            raise ValueError(
                f"Invalid first iteration: must not be negative, got {first_iteration}."
            )
        if initial is not None and initial.depth.shape != (frame.height, frame.width):
            raise ValueError(
                f"Invalid initial depth map: must be {(frame.height, frame.width)}, got {initial.depth.shape}."
            )
        cost = PatchCost(frame, self.parameters)
        state = PlaneState.start(frame, cost, initial, seed)
        aggregator = ViewAggregator(self.parameters)
        chunk = self.parameters.pixel_chunk_size
        valid = torch.flatten(frame.is_valid)
        parity = (
            torch.arange(frame.height, device=frame.device)[:, None]
            + torch.arange(frame.width, device=frame.device)[None]
        ) % 2
        colors = [
            torch.nonzero(valid & (torch.flatten(parity) == color))[:, 0]
            for color in (0, 1)
        ]
        chunks = [list(torch.split(pixels, chunk)) for pixels in colors]
        # Reference patches never change: keep them between passes when they fit.
        sample_count = int(torch.sum(valid)) * len(self.parameters.window_offsets)
        cached = (
            [[cost.reference_patches(indices) for indices in group] for group in chunks]
            if sample_count <= self.parameters.cached_patch_samples
            else None
        )

        def patches_of(color: int, position: int) -> tuple[torch.Tensor, torch.Tensor]:
            if cached is not None:
                return cached[color][position]
            return cost.reference_patches(chunks[color][position])

        for color, group in enumerate(chunks):
            for position, indices in enumerate(group):
                patches = patches_of(color, position)
                photometric, geometric = cost.view_costs(
                    indices, state.depth[indices], state.normal[indices], patches
                )
                state.cost[indices] = aggregator.aggregate(
                    photometric[None],
                    None if geometric is None else geometric[None],
                    None,
                )[0]
        regions = [
            torch.tensor(region, device=frame.device)
            for region in self.parameters.propagation.regions()
        ]
        for iteration in range(first_iteration, first_iteration + iterations):
            for color, group in enumerate(chunks):
                draws = state.refinement_draws(len(colors[color]))
                start = 0
                for position, indices in enumerate(group):
                    patches = patches_of(color, position)
                    weights = self._propagate(
                        state, cost, aggregator, regions, indices, patches, iteration
                    )
                    stop = start + len(indices)
                    self._refine(
                        state,
                        cost,
                        aggregator,
                        indices,
                        patches,
                        weights,
                        iteration,
                        draws.chunk(start, stop),
                    )
                    start = stop
        depth = torch.where(valid, state.depth, torch.zeros_like(state.depth))
        shape = (frame.height, frame.width)
        return DepthMap(
            depth=depth.reshape(shape).cpu().numpy(),
            normal=state.normal.reshape(*shape, 3).cpu().numpy(),
            cost=state.cost.reshape(shape).cpu().numpy(),
        )

    def _propagate(
        self,
        state: PlaneState,
        cost: PatchCost,
        aggregator: ViewAggregator,
        regions: list[torch.Tensor],
        indices: torch.Tensor,
        patches: tuple[torch.Tensor, torch.Tensor],
        iteration: int,
    ) -> torch.Tensor | None:
        # Take the best of the pixel's plane and those its neighbors offer in
        # each region, (row, column) offsets; return the view weights the
        # candidates chose.
        frame = cost.frame
        width, height = frame.width, frame.height
        rows = indices // width
        columns = indices % width
        depths = [state.depth[indices]]
        normals = [state.normal[indices]]
        valids = [torch.ones_like(indices, dtype=torch.bool)]
        rays = cost.rays[indices]
        for offsets in regions:
            neighbor_rows = rows[:, None] + offsets[None, :, 0]
            neighbor_columns = columns[:, None] + offsets[None, :, 1]
            is_inside = (
                (neighbor_rows >= 0)
                & (neighbor_rows < height)
                & (neighbor_columns >= 0)
                & (neighbor_columns < width)
            )
            neighbors = torch.clamp(neighbor_rows, 0, height - 1) * width + torch.clamp(
                neighbor_columns, 0, width - 1
            )
            neighbor_costs = torch.where(is_inside, state.cost[neighbors], _INFINITE)
            best = torch.argmin(neighbor_costs, dim=1)
            chosen = torch.gather(neighbors, 1, best[:, None])[:, 0]
            has_neighbor = torch.isfinite(
                torch.gather(neighbor_costs, 1, best[:, None])[:, 0]
            )
            normal = state.normal[chosen]
            point = state.depth[chosen, None] * cost.rays[chosen]
            facing = torch.sum(normal * rays, dim=1)
            safe_facing = torch.where(facing < -1e-6, facing, -torch.ones_like(facing))
            depth = torch.sum(normal * point, dim=1) / safe_facing
            depths.append(depth)
            normals.append(normal)
            valids.append(has_neighbor & (facing < -1e-6) & state.is_in_range(depth))
        return self._choose(
            state,
            cost,
            aggregator,
            indices,
            patches,
            depths,
            normals,
            valids,
            iteration,
            None,
        )

    def _refine(
        self,
        state: PlaneState,
        cost: PatchCost,
        aggregator: ViewAggregator,
        indices: torch.Tensor,
        patches: tuple[torch.Tensor, torch.Tensor],
        weights: torch.Tensor | None,
        iteration: int,
        draws: RefinementDraws,
    ) -> None:
        # Try perturbed and random variants of the pixel's depth and normal.
        parameters = self.parameters
        decay = 0.5**iteration
        rays = cost.rays[indices]
        depth = state.depth[indices]
        normal = state.normal[indices]
        random_depth = draws.random_depths
        random_normal = PlaneState.facing_normals(draws.random_normal_noise, rays)
        scale = parameters.depth_perturbation * decay
        perturbed_depth = depth * (1.0 + scale * (2.0 * draws.depth_steps - 1.0))
        perturbed_normal = torch.nn.functional.normalize(
            normal + parameters.normal_perturbation * decay * draws.normal_noise,
            dim=1,
        )
        perturbed_normal = torch.where(
            (torch.sum(perturbed_normal * rays, dim=1) < -1e-6)[:, None],
            perturbed_normal,
            normal,
        )
        perturbed_depth = torch.clamp(perturbed_depth, *state.depth_range)
        candidates = (
            (perturbed_depth, normal),
            (depth, perturbed_normal),
            (perturbed_depth, perturbed_normal),
            (random_depth, normal),
            (depth, random_normal),
            (random_depth, random_normal),
        )
        valid = torch.ones_like(indices, dtype=torch.bool)
        _ = self._choose(
            state,
            cost,
            aggregator,
            indices,
            patches,
            [candidate[0] for candidate in candidates],
            [candidate[1] for candidate in candidates],
            [valid] * len(candidates),
            iteration,
            weights,
            keep_current=True,
        )

    @staticmethod
    def _choose(
        state: PlaneState,
        cost: PatchCost,
        aggregator: ViewAggregator,
        indices: torch.Tensor,
        patches: tuple[torch.Tensor, torch.Tensor],
        depths: list[torch.Tensor],
        normals: list[torch.Tensor],
        valids: list[torch.Tensor],
        iteration: int,
        weights: torch.Tensor | None,
        keep_current: bool = False,
    ) -> torch.Tensor | None:
        # Evaluate the candidates and store the best of them, or keep the
        # current plane when it costs less; return the view weights used.
        photometric: list[torch.Tensor] = []
        geometric: list[torch.Tensor] = []
        for depth, normal, valid in zip(depths, normals, valids, strict=True):
            safe_depth = torch.where(valid, depth, torch.ones_like(depth))
            view_photometric, view_geometric = cost.view_costs(
                indices, safe_depth, normal, patches
            )
            photometric.append(
                torch.where(
                    valid[None],
                    view_photometric,
                    torch.full_like(view_photometric, 2.0),
                )
            )
            if view_geometric is not None:
                geometric.append(view_geometric)
        stacked = torch.stack(photometric)
        stacked_geometric = torch.stack(geometric) if geometric else None
        if weights is None and not keep_current:
            weights = aggregator.weights(stacked, iteration)
        aggregated = aggregator.aggregate(stacked, stacked_geometric, weights)
        aggregated = torch.where(
            torch.stack(valids), aggregated, torch.full_like(aggregated, _INFINITE)
        )
        best_cost, best = torch.min(aggregated, dim=0)
        if keep_current:
            improves = best_cost < state.cost[indices]
        else:
            improves = torch.isfinite(best_cost)
        all_depths = torch.stack(depths)
        all_normals = torch.stack(normals)
        selection = torch.arange(len(indices), device=indices.device)
        chosen_depth = all_depths[best, selection]
        chosen_normal = all_normals[best, selection]
        # Masked writes rather than boolean indexing, which would wait for the device.
        state.depth[indices] = torch.where(improves, chosen_depth, state.depth[indices])
        state.normal[indices] = torch.where(
            improves[:, None], chosen_normal, state.normal[indices]
        )
        state.cost[indices] = torch.where(improves, best_cost, state.cost[indices])
        return weights
