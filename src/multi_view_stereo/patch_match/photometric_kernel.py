from __future__ import annotations

from abc import ABC, abstractmethod

import torch

MAX_PHOTOMETRIC_COST = 2.0
"""The cost of a patch that has no defined correlation, one minus the lowest NCC, -1."""


class PhotometricKernel(ABC):
    """
    Evaluates the weighted NCC cost of plane hypotheses in every source view.

    The plane of a hypothesis with unit normal ``n`` through the point ``x``
    of a reference pixel, at the distance ``d = -n . x``, induces the
    homography ``K_s (R_s - t_s n^T / d) K^-1`` into a source; a reference
    pixel ``p`` maps to ``M_s p - e_s (q . p)``, with the transfer
    ``M_s = K_s R_s K^-1``, the epipole ``e_s = K_s t_s`` and the plane vector
    ``q = K^-T n / d``. Each patch sample is mapped so, sampled bilinearly
    from the source, and weighs as much as the valid source pixels it
    interpolates: samples outside a source, off its valid pixels, or behind
    its camera drop out, and a sample's intensity averages valid pixels only.
    A patch that keeps less than half its weight, or whose weighted intensity
    variance in the reference or the source is at most ``minimum_variance``,
    costs :data:`MAX_PHOTOMETRIC_COST`; otherwise its cost is one minus the
    weighted NCC, clamped to ``[0, 2]``.
    """

    @abstractmethod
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

        Parameters
        ----------
        sources : torch.Tensor
            Source intensities times their validity, and the validity, zero
            beyond each source, (S, 2, Hs, Ws).
        transfers : torch.Tensor
            Transfers ``K_s R_s K^-1``, (S, 3, 3).
        epipoles : torch.Tensor
            Epipoles ``K_s t_s``, (S, 3).
        pixels : torch.Tensor
            Homogeneous (column, row, 1) reference pixels, (N, 3).
        planes : torch.Tensor
            Plane vectors ``K^-T n / d``, (N, 3).
        offsets : torch.Tensor
            (Row, column) offsets of the patch samples, (K, 2).
        reference : torch.Tensor
            Reference intensities of the samples, (N, K).
        weights : torch.Tensor
            Sample weights of each patch, summing to one, (N, K).
        minimum_variance : float
            Largest weighted intensity variance of a patch without a cost.
        """
