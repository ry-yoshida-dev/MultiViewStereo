from __future__ import annotations

from enum import Enum

import torch


class MatchingCost(Enum):
    """
    Photometric cost of a patch in a source view: one minus a weighted normalized cross-correlation.

    Both are invariant to affine changes of brightness, and lie in [0, 2].

    Attributes
    ----------
    BILATERAL_NCC : MatchingCost
        Samples weighted by their spatial distance from the patch center and
        their intensity difference from it in the reference view, COLMAP's
        bilateral NCC (Schönberger et al., 2016): a patch that straddles a
        depth edge is matched by the side its center lies on, which keeps
        edges sharp. The default.
    NCC : MatchingCost
        Every sample weighted equally, as Gipuma and ACMH do: cheaper to
        reason about, and less noisy in textureless areas, where the
        intensity weights of the bilateral cost amplify noise.
    """

    BILATERAL_NCC = "bilateral_ncc"
    NCC = "ncc"

    def weights(
        self,
        reference: torch.Tensor,
        offsets: torch.Tensor,
        spatial_width: float,
        intensity_width: float,
    ) -> torch.Tensor:
        """
        Return the weight of every sample of every patch, summing to one per patch, (N, K).

        Parameters
        ----------
        reference : torch.Tensor
            Reference intensities of the K samples of N patches, the center
            first, (N, K).
        offsets : torch.Tensor
            Pixel offsets of the samples from the center, (K, 2).
        spatial_width : float
            Standard deviation of the spatial weight, in pixels.
        intensity_width : float
            Standard deviation of the intensity weight, for intensities in [0, 1].
        """
        match self:
            case MatchingCost.BILATERAL_NCC:
                spatial = torch.sum(offsets * offsets, dim=1) / (2.0 * spatial_width**2)
                difference = reference - reference[:, :1]
                weights = torch.exp(
                    -spatial[None]
                    - difference * difference / (2.0 * intensity_width**2)
                )
            case MatchingCost.NCC:
                weights = torch.ones_like(reference)
        return weights / torch.sum(weights, dim=1, keepdim=True)
