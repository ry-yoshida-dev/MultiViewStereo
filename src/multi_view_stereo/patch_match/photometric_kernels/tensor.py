from __future__ import annotations

from dataclasses import dataclass
from typing import override

import torch
from torch.nn import functional

from ..photometric_kernel import MAX_PHOTOMETRIC_COST, PhotometricKernel


@dataclass(frozen=True)
class TensorPhotometricKernel(PhotometricKernel):
    """
    The photometric cost in tensor operations, on any device.

    The samples of all patches in a group of sources are built at once,
    (S, N, K), from the mapped patch center and the derivatives of the
    mapping along the columns and rows, sampled in one ``grid_sample`` call,
    and reduced to the weighted moments of the NCC by contractions with the
    reference terms.

    Parameters
    ----------
    max_sample_count : int, default 2**24
        Most samples, S N K, built in one group; about ten float tensors of
        that size are alive at once, so it bounds the memory of a call.

    Raises
    ------
    ValueError
        If the sample count is not positive.
    """

    max_sample_count: int = 2**24

    def __post_init__(self) -> None:
        """Validate the group size."""
        if self.max_sample_count < 1:
            raise ValueError(
                f"Invalid max sample count: must be positive, got {self.max_sample_count}."
            )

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
        """
        source_count = len(sources)
        samples_per_source = max(len(pixels) * len(offsets), 1)
        group = max(min(self.max_sample_count // samples_per_source, source_count), 1)
        # Map straight into grid_sample's [-1, 1] coordinates: with
        # align_corners=True, column 0 maps to -1 and column Ws - 1 to 1, so
        # the rows of A M are (a M_0 - M_2, b M_1 - M_2, M_2).
        padded_height = int(sources.shape[2])
        padded_width = int(sources.shape[3])
        scales = (2.0 / max(padded_width - 1, 1), 2.0 / max(padded_height - 1, 1))
        transfers = torch.stack(
            (
                scales[0] * transfers[:, 0] - transfers[:, 2],
                scales[1] * transfers[:, 1] - transfers[:, 2],
                transfers[:, 2],
            ),
            dim=1,
        )
        epipoles = torch.stack(
            (
                scales[0] * epipoles[:, 0] - epipoles[:, 2],
                scales[1] * epipoles[:, 1] - epipoles[:, 2],
                epipoles[:, 2],
            ),
            dim=1,
        )
        return torch.cat(
            [
                self._group_costs(
                    sources[start : start + group],
                    transfers[start : start + group],
                    epipoles[start : start + group],
                    pixels,
                    planes,
                    offsets,
                    reference,
                    weights,
                    minimum_variance,
                )
                for start in range(0, source_count, group)
            ]
        )

    @staticmethod
    def _group_costs(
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
        # The costs in a group of sources whose maps lead to grid coordinates.
        # The mapping M p - e (q . p) and its derivatives along columns and
        # rows, M[:, j] - e q_j, each (S, N, 3).
        centers = (pixels @ transfers.transpose(1, 2)) - epipoles[:, None] * torch.sum(
            planes * pixels, dim=1
        )[None, :, None]
        along_columns = (
            transfers[:, None, :, 0] - epipoles[:, None] * planes[None, :, 0, None]
        )
        along_rows = (
            transfers[:, None, :, 1] - epipoles[:, None] * planes[None, :, 1, None]
        )
        columns = offsets[:, 1]
        rows = offsets[:, 0]

        def coordinate(axis: int) -> torch.Tensor:
            shifted = torch.addcmul(
                centers[..., axis, None], columns, along_columns[..., axis, None]
            )
            return torch.addcmul(shifted, rows, along_rows[..., axis, None])

        z = coordinate(2)
        is_behind = z <= 1e-9
        inverse = torch.where(is_behind, 1.0, torch.reciprocal(z))
        grid = torch.stack((coordinate(0) * inverse, coordinate(1) * inverse), dim=-1)
        # A sample behind the source camera lands outside the grid.
        _ = grid.masked_fill_(is_behind[..., None], -2.0)
        sampled = functional.grid_sample(
            sources, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        # Validity-weighted intensity b and validity a: weight a, value b / a.
        # Moments about shifts, the first reference sample and the source value
        # there, keep the variances clear of cancellation in floats.
        validity = sampled[:, 1]
        values = sampled[:, 0] / torch.clamp(validity, min=1e-6)
        values = values - values[..., :1]
        weighted = validity * values
        reference = reference - reference[:, :1]
        weighted_reference = weights * reference
        moments = torch.einsum(
            "snk,nkc->snc",
            validity,
            torch.stack(
                (weights, weighted_reference, weighted_reference * reference), dim=-1
            ),
        )
        cross = torch.einsum(
            "snk,nkc->snc", weighted, torch.stack((weights, weighted_reference), dim=-1)
        )
        squares = torch.einsum("snk,nk->sn", weighted * values, weights)
        total = moments[..., 0]
        safe_total = torch.clamp(total, min=1e-12)
        mean_reference = moments[..., 1] / safe_total
        mean_source = cross[..., 0] / safe_total
        variance_reference = moments[..., 2] / safe_total - mean_reference**2
        variance_source = squares / safe_total - mean_source**2
        covariance = cross[..., 1] / safe_total - mean_reference * mean_source
        is_defined = (
            (total >= 0.5)
            & (variance_reference > minimum_variance)
            & (variance_source > minimum_variance)
        )
        correlation = covariance / torch.sqrt(
            torch.clamp(variance_reference * variance_source, min=1e-20)
        )
        cost = torch.clamp(1.0 - correlation, 0.0, MAX_PHOTOMETRIC_COST)
        return torch.where(is_defined, cost, MAX_PHOTOMETRIC_COST)
