from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from array_type import IntegerArray

from ..depth_map import DepthMap
from ..undistortion import PinholeView


@dataclass(frozen=True, eq=False)
class ReferenceFrame:
    """
    A reference view and its source views as tensors on the compute device.

    Source images are padded to one size so that they are sampled in one
    batch; each keeps its own size for the bounds of its samples.

    Attributes
    ----------
    image : torch.Tensor
        Reference intensities, (H, W).
    is_valid : torch.Tensor
        Whether each reference pixel saw its image, (H, W).
    matrix : torch.Tensor
        Reference camera matrix K, (3, 3).
    inverse_matrix : torch.Tensor
        Its inverse, (3, 3).
    sources : torch.Tensor
        Source intensities times their validity, and the validity, padded
        with zeros to (S, 2, Hs, Ws): bilinear samples of both give the
        weight of a sample and, divided, its intensity over valid pixels only.
    source_sizes : torch.Tensor
        Width and height of each source, (S, 2).
    source_matrices : torch.Tensor
        Source camera matrices, (S, 3, 3).
    rotations : torch.Tensor
        Rotations from the reference camera frame to each source's, (S, 3, 3).
    translations : torch.Tensor
        Translations of the same transforms, (S, 3).
    source_depths : torch.Tensor or None
        Source depth maps padded to (S, 1, Hs, Ws), zero without a depth, for
        geometric consistency; None in the photometric stage.
    depth_range : tuple[float, float]
        Nearest and farthest depth of the reference.
    """

    image: torch.Tensor
    is_valid: torch.Tensor
    matrix: torch.Tensor
    inverse_matrix: torch.Tensor
    sources: torch.Tensor
    source_sizes: torch.Tensor
    source_matrices: torch.Tensor
    rotations: torch.Tensor
    translations: torch.Tensor
    source_depths: torch.Tensor | None
    depth_range: tuple[float, float]

    @classmethod
    def from_views(
        cls,
        views: Sequence[PinholeView],
        reference: int,
        sources: IntegerArray,
        depth_range: tuple[float, float],
        device: torch.device,
        source_depths: Sequence[DepthMap] | None = None,
    ) -> ReferenceFrame:
        """
        Gather the tensors of ``reference`` and its ``sources``.

        Parameters
        ----------
        views : Sequence[PinholeView]
            Every view.
        reference : int
            The reference view.
        sources : IntegerArray
            Its source views, at least one.
        depth_range : tuple[float, float]
            Nearest and farthest depth of the reference.
        device : torch.device
            Compute device.
        source_depths : Sequence[DepthMap] or None, default None
            Depth maps of the sources, in their order, for geometric consistency.

        Raises
        ------
        ValueError
            If there are no sources, the depth maps do not match them, or the
            depth range does not satisfy ``0 < near <= far < inf``.
        """
        if len(sources) == 0:
            raise ValueError(f"Invalid sources: view {reference} has none.")
        near, far = float(depth_range[0]), float(depth_range[1])
        if not 0.0 < near <= far < math.inf:
            raise ValueError(
                f"Invalid depth range: must satisfy 0 < near <= far < inf, got {near} and {far}."
            )
        source_list = [
            views[int(sources.item(position))] for position in range(len(sources))
        ]
        if source_depths is not None and len(source_depths) != len(source_list):
            raise ValueError("Invalid source depths: one depth map per source.")
        height = max(view.height for view in source_list)
        width = max(view.width for view in source_list)
        padded = np.zeros((len(source_list), 2, height, width), dtype=np.float32)
        depths = np.zeros((len(source_list), 1, height, width), dtype=np.float32)
        rotations = np.empty((len(source_list), 3, 3))
        translations = np.empty((len(source_list), 3))
        view = views[reference]
        for index, source in enumerate(source_list):
            padded[index, 0, : source.height, : source.width] = np.where(
                source.is_valid, source.gray, 0.0
            )
            padded[index, 1, : source.height, : source.width] = source.is_valid
            # x_source = R_s (R_r^T (x_ref - t_r)) + t_s
            rotations[index] = source.rotation @ view.rotation.T
            translations[index] = (
                source.translation - rotations[index] @ view.translation
            )
            if source_depths is not None:
                depth = source_depths[index].depth
                if depth.shape != source.gray.shape:
                    raise ValueError(
                        "Invalid source depths: must match the source sizes."
                    )
                depths[index, 0, : source.height, : source.width] = depth

        def tensor(
            array: np.ndarray[tuple[int, ...], np.dtype[np.generic]],
        ) -> torch.Tensor:
            return torch.tensor(np.asarray(array, dtype=np.float32), device=device)

        return cls(
            image=tensor(view.gray),
            is_valid=torch.tensor(np.asarray(view.is_valid), device=device),
            matrix=tensor(view.matrix),
            inverse_matrix=tensor(np.linalg.inv(view.matrix)),
            sources=tensor(padded),
            source_sizes=tensor(
                np.array([[source.width, source.height] for source in source_list])
            ),
            source_matrices=tensor(np.stack([source.matrix for source in source_list])),
            rotations=tensor(rotations),
            translations=tensor(translations),
            source_depths=tensor(depths) if source_depths is not None else None,
            depth_range=(near, far),
        )

    @property
    def height(self) -> int:
        """Return the reference height H."""
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        """Return the reference width W."""
        return int(self.image.shape[1])

    @property
    def source_count(self) -> int:
        """Return the number of sources S."""
        return int(self.sources.shape[0])

    @property
    def device(self) -> torch.device:
        """Return the compute device."""
        return self.image.device
