from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class RefinementDraws:
    """
    The random numbers of one refinement pass over a set of pixels.

    They are drawn for all the pixels of a pass at once and sliced per chunk,
    so that the result does not depend on the chunk size.

    Attributes
    ----------
    random_depths : torch.Tensor
        Random depths, uniform in inverse depth, (N,).
    random_normal_noise : torch.Tensor
        Standard normal 3-vectors from which random normals are made, (N, 3).
    depth_steps : torch.Tensor
        Uniform draws in [0, 1) of the depth perturbations, (N,).
    normal_noise : torch.Tensor
        Standard normal 3-vectors of the normal perturbations, (N, 3).
    """

    random_depths: torch.Tensor
    random_normal_noise: torch.Tensor
    depth_steps: torch.Tensor
    normal_noise: torch.Tensor

    def chunk(self, start: int, stop: int) -> RefinementDraws:
        """
        Return the draws of the pixels from ``start`` to ``stop``.

        Parameters
        ----------
        start : int
            First pixel of the chunk.
        stop : int
            One past its last pixel.
        """
        return RefinementDraws(
            random_depths=self.random_depths[start:stop],
            random_normal_noise=self.random_normal_noise[start:stop],
            depth_steps=self.depth_steps[start:stop],
            normal_noise=self.normal_noise[start:stop],
        )
