from __future__ import annotations

import math
from dataclasses import dataclass

from .kernel_backend import KernelBackend
from .matching_cost import MatchingCost
from .propagation_pattern import PropagationPattern
from .view_weighting import ViewWeighting


@dataclass(frozen=True)
class PatchMatchParameters:
    """
    Settings of PatchMatch stereo, with ACMH's and ACMM's defaults.

    Every pixel holds a plane, a depth and a normal in the reference camera,
    whose induced homography maps its patch into the source views. Random
    planes are improved by checkerboard propagation from neighbors and by
    random refinement (Bleyer et al., 2011; Galliani et al., 2015; Xu and Tao,
    2019); a second stage adds the geometric consistency of the depth maps of
    the source views (Schönberger et al., 2016; Xu and Tao, 2019).

    Parameters
    ----------
    matching_cost : MatchingCost, default MatchingCost.BILATERAL_NCC
        Photometric cost of a patch.
    view_weighting : ViewWeighting, default ViewWeighting.MULTI_HYPOTHESIS
        How the view costs of a hypothesis make one cost.
    propagation : PropagationPattern, default PropagationPattern.ADAPTIVE_CHECKERBOARD
        Neighbors that offer hypotheses.
    kernel_backend : KernelBackend, default KernelBackend.AUTO
        Implementation of the photometric cost.
    window_radius : int, default 5
        Half the side of the patch, ACMM's 11-pixel patch.
    window_step : int, default 2
        Spacing of the patch samples, ACMM's 2: the 6 x 6 samples of an
        11-pixel patch, at odd offsets, and the center, 37 samples.
    spatial_width : float or None, default None
        Spatial standard deviation of the bilateral weights in pixels; None for
        the window radius, as COLMAP does.
    intensity_width : float, default 0.2
        Intensity standard deviation of the bilateral weights, COLMAP's 0.2.
    minimum_variance : float, default 1e-5
        Smallest intensity variance of a patch with a cost, COLMAP's; flatter
        patches cost the maximum, 2.
    photometric_iterations : int, default 3
        Iterations of the photometric stage, ACMH's 3.
    geometric_iterations : int, default 2
        Iterations of the stage with geometric consistency; 0 skips the stage.
    geometric_weight : float, default 0.2
        Weight of the reprojection error in the cost, ACMM's 0.2.
    geometric_max_error : float, default 3.0
        Reprojection error in pixels at which its cost saturates, ACMM's 3.
    good_threshold : float, default 0.8
        Initial cost below which a candidate votes for a view, ACMH's 0.8.
    threshold_decay : float, default 90.0
        ACMH's ``alpha``: the threshold at iteration ``t`` is
        ``good_threshold * exp(-t^2 / threshold_decay)``.
    bad_threshold : float, default 1.2
        Cost above which a candidate votes against a view, ACMH's 1.2.
    minimum_good_count : int, default 2
        A view counts with more good votes than this, ACMH's 2.
    max_bad_count : int, default 3
        A view counts with fewer bad votes than this, ACMH's 3.
    confidence_width : float, default 0.3
        Width of the confidence ``exp(-m^2 / (2 width^2))`` of a cost ``m``,
        ACMH's 0.3.
    best_view_count : int, default 3
        Views averaged by ``ViewWeighting.BEST_K``, and at the start of a stage.
    depth_perturbation : float, default 0.1
        Relative range of the depth perturbation of refinement at the first
        iteration; it halves every iteration.
    normal_perturbation : float, default radians(15)
        Standard deviation of the Gaussian noise added to each component of a
        unit normal to perturb it, at the first iteration; it halves every
        iteration. Small values approximate the angular standard deviation.
    pixel_chunk_size : int, default 65536
        Pixels evaluated at once, which bounds the memory of a step. The
        random numbers of a pass are drawn for all its pixels at once, so the
        result does not depend on it.
    cached_patch_samples : int, default 2**25
        Most reference patch samples kept on the device between passes;
        larger images rebuild their patches in every pass.
    seed : int, default 0
        Seed of the random hypotheses; each reference view draws from its own
        stream, so the result does not depend on the order of the views.

    Raises
    ------
    ValueError
        If a count, width, or threshold is out of range.
    """

    matching_cost: MatchingCost = MatchingCost.BILATERAL_NCC
    view_weighting: ViewWeighting = ViewWeighting.MULTI_HYPOTHESIS
    propagation: PropagationPattern = PropagationPattern.ADAPTIVE_CHECKERBOARD
    kernel_backend: KernelBackend = KernelBackend.AUTO
    window_radius: int = 5
    window_step: int = 2
    spatial_width: float | None = None
    intensity_width: float = 0.2
    minimum_variance: float = 1e-5
    photometric_iterations: int = 3
    geometric_iterations: int = 2
    geometric_weight: float = 0.2
    geometric_max_error: float = 3.0
    good_threshold: float = 0.8
    threshold_decay: float = 90.0
    bad_threshold: float = 1.2
    minimum_good_count: int = 2
    max_bad_count: int = 3
    confidence_width: float = 0.3
    best_view_count: int = 3
    depth_perturbation: float = 0.1
    normal_perturbation: float = math.radians(15.0)
    pixel_chunk_size: int = 65536
    cached_patch_samples: int = 2**25
    seed: int = 0

    def __post_init__(self) -> None:
        """Validate the settings."""
        positive_counts = {
            "window radius": self.window_radius,
            "window step": self.window_step,
            "photometric iterations": self.photometric_iterations,
            "best view count": self.best_view_count,
            "pixel chunk size": self.pixel_chunk_size,
        }
        for name, count in positive_counts.items():
            if count < 1:
                raise ValueError(f"Invalid {name}: must be positive, got {count}.")
        for name, count in {
            "geometric iterations": self.geometric_iterations,
            "minimum good count": self.minimum_good_count,
            "max bad count": self.max_bad_count,
            "cached patch samples": self.cached_patch_samples,
        }.items():
            if count < 0:
                raise ValueError(f"Invalid {name}: must not be negative, got {count}.")
        positive_values = {
            "intensity width": self.intensity_width,
            "geometric max error": self.geometric_max_error,
            "threshold decay": self.threshold_decay,
            "confidence width": self.confidence_width,
            "depth perturbation": self.depth_perturbation,
            "normal perturbation": self.normal_perturbation,
        }
        if self.spatial_width is not None:
            positive_values["spatial width"] = self.spatial_width
        for name, value in positive_values.items():
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name}: must be positive and finite, got {value}."
                )
        for name, value in {
            "minimum variance": self.minimum_variance,
            "geometric weight": self.geometric_weight,
        }.items():
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(
                    f"Invalid {name}: must be finite and not negative, got {value}."
                )
        if not 0.0 < self.good_threshold < self.bad_threshold <= 2.0:
            raise ValueError(
                "Invalid thresholds: must satisfy 0 < good < bad <= 2, got "
                + f"{self.good_threshold} and {self.bad_threshold}."
            )

    @property
    def window_offsets(self) -> list[tuple[int, int]]:
        """Return the (row, column) offsets of the patch samples, the center first."""
        steps = range(-self.window_radius, self.window_radius + 1, self.window_step)
        offsets = [(row, column) for row in steps for column in steps]
        if (0, 0) in offsets:
            offsets.remove((0, 0))
        return [(0, 0), *offsets]
