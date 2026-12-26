from __future__ import annotations

from enum import Enum


class ViewWeighting(Enum):
    """
    How the costs of a hypothesis in the source views make one cost.

    Attributes
    ----------
    MULTI_HYPOTHESIS : ViewWeighting
        ACMH's multi-hypothesis joint view selection (Xu and Tao, 2019): the
        candidate hypotheses of a pixel vote for the views in which they match
        well. A view counts when more than ``minimum_good_count`` candidates
        cost less than a threshold that tightens with the iterations and fewer
        than ``max_bad_count`` cost more than ``bad_threshold``; its weight is
        the mean confidence of its good costs, and the cost of a hypothesis is
        the weighted mean of its view costs. Occluded and unrelated views drop
        out per pixel. The default.
    BEST_K : ViewWeighting
        The mean of the ``best_view_count`` lowest view costs of each
        hypothesis, Gipuma's choice (Galliani et al., 2015): simple, and robust
        to occlusion when the views seeing a point outnumber that count, but
        biased toward views that match by chance in repetitive texture.
    """

    MULTI_HYPOTHESIS = "multi_hypothesis"
    BEST_K = "best_k"
