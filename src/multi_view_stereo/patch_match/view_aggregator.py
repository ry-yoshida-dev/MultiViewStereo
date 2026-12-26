from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .parameters import PatchMatchParameters
from .view_weighting import ViewWeighting


@dataclass(frozen=True)
class ViewAggregator:
    """
    Turn the view costs of candidate hypotheses into one cost per candidate.

    With ``ViewWeighting.MULTI_HYPOTHESIS``, the candidates of a pixel choose
    the weights of its views once per propagation, and the refinement of the
    pixel reuses them, as ACMH does; a pixel whose candidates select no view
    falls back to the mean of its best views. With ``ViewWeighting.BEST_K``,
    every candidate takes the mean of its own best views.

    The cost of a candidate in a view is its photometric cost plus
    ``geometric_weight`` times its geometric cost, when there is one; only
    the photometric costs vote for the views.

    Parameters
    ----------
    parameters : PatchMatchParameters
        View weighting settings.
    """

    parameters: PatchMatchParameters

    def weights(self, photometric: torch.Tensor, iteration: int) -> torch.Tensor | None:
        """
        Return the weight of every view of every pixel, (S, N), or None for ``BEST_K``.

        Parameters
        ----------
        photometric : torch.Tensor
            Photometric costs of the C candidates of N pixels in S views,
            (C, S, N); candidates that are not valid cost the maximum.
        iteration : int
            Iteration, from zero, which tightens the good threshold.
        """
        parameters = self.parameters
        match parameters.view_weighting:
            case ViewWeighting.BEST_K:
                return None
            case ViewWeighting.MULTI_HYPOTHESIS:
                threshold = parameters.good_threshold * math.exp(
                    -(iteration**2) / parameters.threshold_decay
                )
                is_good = photometric < threshold
                good_counts = torch.sum(is_good, dim=0)
                bad_counts = torch.sum(photometric > parameters.bad_threshold, dim=0)
                is_selected = (good_counts > parameters.minimum_good_count) & (
                    bad_counts < parameters.max_bad_count
                )
                confidence = torch.exp(
                    -(photometric**2) / (2.0 * parameters.confidence_width**2)
                )
                mean_confidence = torch.sum(confidence * is_good, dim=0) / torch.clamp(
                    good_counts, min=1
                )
                return torch.where(
                    is_selected, mean_confidence, torch.zeros_like(mean_confidence)
                )

    def aggregate(
        self,
        photometric: torch.Tensor,
        geometric: torch.Tensor | None,
        weights: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        Return the cost of every candidate, (C, N).

        Parameters
        ----------
        photometric : torch.Tensor
            Photometric costs, (C, S, N).
        geometric : torch.Tensor or None
            Geometric costs, (C, S, N), or None.
        weights : torch.Tensor or None
            View weights from :meth:`weights`, (S, N), or None for the best views.
        """
        parameters = self.parameters
        costs = (
            photometric
            if geometric is None
            else photometric + parameters.geometric_weight * geometric
        )
        count = min(parameters.best_view_count, int(costs.shape[1]))
        best = torch.mean(torch.topk(costs, count, dim=1, largest=False).values, dim=1)
        if weights is None:
            return best
        total = torch.sum(weights, dim=0)
        weighted = torch.sum(weights[None] * costs, dim=1) / torch.clamp(
            total, min=1e-12
        )
        return torch.where(total[None] > 0.0, weighted, best)
