from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import cast, override

import torch

from ..photometric_kernel import PhotometricKernel


@cache
def _kernel() -> Callable[..., None]:
    # Compiled once per process, on first use.
    source = resources.files(__package__).joinpath("weighted_ncc.metal").read_text()
    library = cast(object, torch.mps.compile_shader(source))
    return cast(Callable[..., None], getattr(library, "weighted_ncc"))  # noqa: B009


@dataclass(frozen=True)
class MetalPhotometricKernel(PhotometricKernel):
    """
    The photometric cost in one fused Metal kernel, on Apple GPUs.

    Each GPU thread evaluates one hypothesis in one source: it maps, samples
    and accumulates the patch's weighted moments in registers, so no
    (S, N, K) intermediate is written to memory; several times faster than
    :class:`TensorPhotometricKernel`, whose costs it reproduces up to
    floating-point rounding.
    """

    @override
    def costs(
        self,
        sources: torch.Tensor,
        transfers: torch.Tensor,
        epipoles: torch.Tensor,
        pixels: torch.Tensor,
        planes: torch.Tensor,
        offsets: torch.Tensor,
        reference: torch.Tensor,
        weights: torch.Tensor,
        minimum_variance: float,
    ) -> torch.Tensor:
        """
        Return the cost of every hypothesis in every source, (S, N).

        See :meth:`PhotometricKernel.costs`.

        Raises
        ------
        ValueError
            If the tensors are not on an MPS device, or there are 2^32 costs or
            more.
        """
        if sources.device.type != "mps":
            raise ValueError(
                f"Invalid device: the Metal kernel runs on MPS, not {sources.device}."
            )
        source_count, _, height, width = sources.shape
        pixel_count, sample_count = reference.shape
        if source_count * pixel_count >= 2**32:
            raise ValueError(
                "Invalid size: the Metal kernel takes fewer than 2^32 costs per call."
            )
        costs = torch.empty(
            (source_count, pixel_count), dtype=torch.float32, device=sources.device
        )
        if costs.numel() == 0:
            return costs

        def buffer(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.to(torch.float32).contiguous()

        _kernel()(
            buffer(sources),
            buffer(transfers),
            buffer(epipoles),
            buffer(pixels),
            buffer(planes),
            buffer(offsets),
            buffer(reference),
            buffer(weights),
            costs,
            source_count,
            pixel_count,
            sample_count,
            height,
            width,
            float(minimum_variance),
            threads=source_count * pixel_count,
        )
        return costs
