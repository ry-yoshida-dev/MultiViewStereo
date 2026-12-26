from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..depth_map import DepthMap
from .patch_cost import PatchCost
from .reference_frame import ReferenceFrame
from .refinement_draws import RefinementDraws


@dataclass(eq=False)
class PlaneState:
    """
    The plane hypotheses and costs of every reference pixel during PatchMatch.

    Depths are drawn uniformly in inverse depth within the depth range, which
    spreads them evenly in disparity; random normals face the camera.

    Attributes
    ----------
    depth : torch.Tensor
        Depth of every pixel, flat, (H W,).
    normal : torch.Tensor
        Unit normal of every pixel in the reference camera, flat, (H W, 3).
    cost : torch.Tensor
        Cost of every pixel's plane, infinite before it is evaluated, (H W,).
    depth_range : tuple[float, float]
        Nearest and farthest depth.
    generator : torch.Generator
        The random stream of the hypotheses.
    """

    depth: torch.Tensor
    normal: torch.Tensor
    cost: torch.Tensor
    depth_range: tuple[float, float]
    generator: torch.Generator

    @classmethod
    def start(
        cls, frame: ReferenceFrame, cost: PatchCost, initial: DepthMap | None, seed: int
    ) -> PlaneState:
        """
        Return random planes, or those of ``initial`` where it has a depth.

        Parameters
        ----------
        frame : ReferenceFrame
            The reference.
        cost : PatchCost
            The costs of the reference, for its pixel rays.
        initial : DepthMap or None
            Planes to start from; its depths are clamped to the depth range,
            its normals are normalized, and pixels without a depth, or whose
            normal is zero or faces away, start at random.
        seed : int
            Seed of the random stream.
        """
        device = frame.device
        generator = torch.Generator(device=device)
        _ = generator.manual_seed(seed)
        count = frame.height * frame.width
        state = cls(
            depth=torch.empty(count, device=device),
            normal=torch.empty((count, 3), device=device),
            cost=torch.full((count,), float("inf"), device=device),
            depth_range=frame.depth_range,
            generator=generator,
        )
        state.depth[:] = state.random_depths(count)
        state.normal[:] = state.random_normals(cost.rays)
        if initial is not None:
            depth = torch.tensor(
                np.asarray(initial.depth, dtype=np.float32).reshape(-1), device=device
            )
            normal = torch.tensor(
                np.asarray(initial.normal, dtype=np.float32).reshape(-1, 3),
                device=device,
            )
            normal = torch.nn.functional.normalize(normal, dim=1)
            given = (depth > 0.0) & (torch.sum(normal * cost.rays, dim=1) < -1e-6)
            state.depth[:] = torch.where(
                given, torch.clamp(depth, *frame.depth_range), state.depth
            )
            state.normal[:] = torch.where(given[:, None], normal, state.normal)
        return state

    @property
    def device(self) -> torch.device:
        """Return the compute device."""
        return self.depth.device

    def uniform(self, count: int) -> torch.Tensor:
        """
        Return ``count`` uniform draws in [0, 1), (count,).

        Parameters
        ----------
        count : int
            Number of draws.
        """
        return torch.rand(count, generator=self.generator, device=self.device)

    def normal_noise(self, count: int) -> torch.Tensor:
        """
        Return ``count`` standard normal 3-vectors, (count, 3).

        Parameters
        ----------
        count : int
            Number of draws.
        """
        return torch.randn((count, 3), generator=self.generator, device=self.device)

    def random_depths(self, count: int) -> torch.Tensor:
        """
        Return ``count`` depths uniform in inverse depth within the range, (count,).

        Parameters
        ----------
        count : int
            Number of draws.
        """
        near, far = self.depth_range
        inverse = 1.0 / far + self.uniform(count) * (1.0 / near - 1.0 / far)
        return 1.0 / inverse

    def random_normals(self, rays: torch.Tensor) -> torch.Tensor:
        """
        Return a uniform random unit normal facing each ray, (N, 3).

        Parameters
        ----------
        rays : torch.Tensor
            Viewing rays, (N, 3).
        """
        return self.facing_normals(self.normal_noise(len(rays)), rays)

    @staticmethod
    def facing_normals(noise: torch.Tensor, rays: torch.Tensor) -> torch.Tensor:
        """
        Return the directions of standard normal ``noise``, turned to face each ray, (N, 3).

        Parameters
        ----------
        noise : torch.Tensor
            Standard normal 3-vectors, (N, 3).
        rays : torch.Tensor
            Viewing rays, (N, 3).
        """
        normals = torch.nn.functional.normalize(noise, dim=1)
        facing = torch.sum(normals * rays, dim=1, keepdim=True)
        return torch.where(facing > 0.0, -normals, normals)

    def refinement_draws(self, count: int) -> RefinementDraws:
        """
        Return the random numbers of a refinement pass over ``count`` pixels.

        Parameters
        ----------
        count : int
            Number of pixels.
        """
        return RefinementDraws(
            random_depths=self.random_depths(count),
            random_normal_noise=self.normal_noise(count),
            depth_steps=self.uniform(count),
            normal_noise=self.normal_noise(count),
        )

    def is_in_range(self, depth: torch.Tensor) -> torch.Tensor:
        """
        Return whether each depth is finite and within the depth range.

        Parameters
        ----------
        depth : torch.Tensor
            Depths of any shape.
        """
        near, far = self.depth_range
        return torch.isfinite(depth) & (depth >= near) & (depth <= far)
