from __future__ import annotations

from dataclasses import dataclass, field

from .device import Device
from .fusion import FusionParameters
from .patch_match import PatchMatchParameters
from .undistortion import PinholeUndistorter
from .view_selection import DepthRangeEstimator, SourceViewSelector


@dataclass(frozen=True)
class ReconstructionParameters:
    """
    Settings of every stage of dense reconstruction.

    Parameters
    ----------
    device : Device, default Device.AUTO
        Compute device of PatchMatch.
    image_scale : float, default 1.0
        Scale in (0, 1] of the images that are matched; the depth maps and the
        fused points have this resolution.
    undistorter : PinholeUndistorter, optional
        Rendering of the images by pinhole cameras.
    source_selector : SourceViewSelector, optional
        Choice of the source views.
    depth_range_estimator : DepthRangeEstimator, optional
        Depth ranges from the sparse points, for views without given ones.
    patch_match : PatchMatchParameters, optional
        PatchMatch settings.
    fusion : FusionParameters, optional
        Fusion checks.
    geometric_rounds : int, default 1
        Rounds of the stage with geometric consistency, each against the
        depth maps of the round before; 0 skips the stage.
    is_schedule_resumed : bool, default False
        Whether the geometric stage continues the perturbation and threshold
        schedule of the photometric stage rather than restarting it, as ACMM
        does.

    Raises
    ------
    ValueError
        If the image scale is not in (0, 1] or the rounds are negative.
    """

    device: Device = Device.AUTO
    image_scale: float = 1.0
    undistorter: PinholeUndistorter = field(default_factory=PinholeUndistorter)
    source_selector: SourceViewSelector = field(default_factory=SourceViewSelector)
    depth_range_estimator: DepthRangeEstimator = field(
        default_factory=DepthRangeEstimator
    )
    patch_match: PatchMatchParameters = field(default_factory=PatchMatchParameters)
    fusion: FusionParameters = field(default_factory=FusionParameters)
    geometric_rounds: int = 1
    is_schedule_resumed: bool = False

    def __post_init__(self) -> None:
        """Validate the image scale and the rounds."""
        if self.geometric_rounds < 0:
            raise ValueError(
                f"Invalid geometric rounds: must not be negative, got {self.geometric_rounds}."
            )
        if not 0.0 < self.image_scale <= 1.0:
            raise ValueError(
                f"Invalid image scale: must lie in (0, 1], got {self.image_scale}."
            )
