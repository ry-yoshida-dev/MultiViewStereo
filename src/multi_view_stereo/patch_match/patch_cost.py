from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch.nn import functional

from .parameters import PatchMatchParameters
from .photometric_kernel import PhotometricKernel
from .reference_frame import ReferenceFrame


@dataclass(frozen=True, eq=False)
class PatchCost:
    """
    The view costs of plane hypotheses at reference pixels.

    The plane ``n . x + d = 0`` of a pixel with depth ``z`` and normal ``n``
    in the reference camera, ``d = -n . x`` for its point ``x``, induces the
    homography ``K_s (R_s - t_s n^T / d) K^-1`` into each source view, which
    maps the samples of the pixel's patch; the photometric kernel of
    ``kernel_backend`` compares them with the reference patch by the
    weighted NCC (:class:`PhotometricKernel`).

    With source depth maps, the geometric cost of a hypothesis in a source is
    its forward-backward reprojection error (Schönberger et al., 2016): its
    point is projected into the source, lifted to the source's depth there,
    and projected back, at the nearest pixel, saturating at
    ``geometric_max_error``.

    Parameters
    ----------
    frame : ReferenceFrame
        The reference and its sources.
    parameters : PatchMatchParameters
        Patch and cost settings.

    Attributes
    ----------
    offsets : torch.Tensor
        (Row, column) offsets of the patch samples, the center first, (K, 2).
    pixels : torch.Tensor
        Homogeneous (column, row, 1) coordinates of every pixel, (H W, 3).
    rays : torch.Tensor
        Ray ``K^-1 (u, v, 1)`` of every pixel, at depth one, (H W, 3).
    kernel : PhotometricKernel
        The implementation of the photometric cost.
    transfers : torch.Tensor
        Transfers ``K_s R_s K^-1`` of the sources, (S, 3, 3).
    epipoles : torch.Tensor
        Epipoles ``K_s t_s`` of the sources, (S, 3).
    inverse_source_matrices : torch.Tensor
        Inverses of the source camera matrices, (S, 3, 3).
    """

    frame: ReferenceFrame
    parameters: PatchMatchParameters
    offsets: torch.Tensor = field(init=False)
    pixels: torch.Tensor = field(init=False)
    rays: torch.Tensor = field(init=False)
    kernel: PhotometricKernel = field(init=False)
    transfers: torch.Tensor = field(init=False)
    epipoles: torch.Tensor = field(init=False)
    inverse_source_matrices: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        """Precompute the patch offsets and the pixel rays."""
        frame = self.frame
        offsets = torch.tensor(
            self.parameters.window_offsets, dtype=torch.float32, device=frame.device
        )
        rows, columns = torch.meshgrid(
            torch.arange(frame.height, device=frame.device, dtype=torch.float32),
            torch.arange(frame.width, device=frame.device, dtype=torch.float32),
            indexing="ij",
        )
        pixels = torch.stack(
            (columns.reshape(-1), rows.reshape(-1), torch.ones_like(rows).reshape(-1)),
            dim=1,
        )
        object.__setattr__(self, "offsets", offsets)
        object.__setattr__(self, "pixels", pixels)
        object.__setattr__(self, "rays", pixels @ frame.inverse_matrix.T)
        object.__setattr__(
            self, "kernel", self.parameters.kernel_backend.build(frame.device)
        )
        object.__setattr__(
            self,
            "transfers",
            frame.source_matrices @ frame.rotations @ frame.inverse_matrix,
        )
        object.__setattr__(
            self,
            "epipoles",
            torch.einsum("sij,sj->si", frame.source_matrices, frame.translations),
        )
        object.__setattr__(
            self, "inverse_source_matrices", torch.inverse(frame.source_matrices)
        )

    def reference_patches(
        self, indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the reference samples of the patches of pixels and their weights, each (N, K).

        Samples beyond the border, or on pixels the reference image does not
        cover, weigh nothing; the center always counts.

        Parameters
        ----------
        indices : torch.Tensor
            Flat pixel indices, (N,).
        """
        frame = self.frame
        offsets = self.offsets.to(torch.long)
        rows = (indices // frame.width)[:, None] + offsets[None, :, 0]
        columns = (indices % frame.width)[:, None] + offsets[None, :, 1]
        is_inside = (
            (rows >= 0)
            & (rows < frame.height)
            & (columns >= 0)
            & (columns < frame.width)
        )
        rows = torch.clamp(rows, 0, frame.height - 1)
        columns = torch.clamp(columns, 0, frame.width - 1)
        values = frame.image[rows, columns]
        parameters = self.parameters
        weights = parameters.matching_cost.weights(
            values,
            self.offsets,
            float(parameters.spatial_width or parameters.window_radius),
            parameters.intensity_width,
        ) * (is_inside & frame.is_valid[rows, columns])
        weights = weights / torch.clamp(
            torch.sum(weights, dim=1, keepdim=True), min=torch.finfo(weights.dtype).tiny
        )
        return values, weights

    def view_costs(
        self,
        indices: torch.Tensor,
        depths: torch.Tensor,
        normals: torch.Tensor,
        patches: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Return the photometric and geometric costs of hypotheses in every source, each (S, N).

        Parameters
        ----------
        indices : torch.Tensor
            Flat pixel indices, (N,).
        depths : torch.Tensor
            Positive depth of each hypothesis, (N,).
        normals : torch.Tensor
            Unit normal of each hypothesis facing the camera, (N, 3).
        patches : tuple[torch.Tensor, torch.Tensor]
            The reference samples and weights of the pixels, from
            :meth:`reference_patches`.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor or None]
            Photometric costs in [0, 2], and the saturated reprojection errors
            in pixels without their weight, None without source depth maps.
        """
        frame = self.frame
        points = depths[:, None] * self.rays[indices]
        distances = -torch.sum(normals * points, dim=1)
        pixels = self.pixels[indices]
        reference, weights = patches
        photometric = self.kernel.costs(
            frame.sources,
            self.transfers,
            self.epipoles,
            pixels,
            (normals / distances[:, None]) @ frame.inverse_matrix,
            self.offsets,
            reference,
            weights,
            self.parameters.minimum_variance,
        )
        if frame.source_depths is None:
            return photometric, None
        return photometric, self._geometric(points, pixels)

    def _geometric(self, points: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
        # Saturated forward-backward reprojection errors, (S, N).
        frame = self.frame
        depths = frame.source_depths
        assert depths is not None
        maximum = self.parameters.geometric_max_error
        # x_s = R_s x + t_s, projected by K_s.
        centers = torch.einsum(
            "sij,snj->sni",
            frame.source_matrices,
            torch.einsum("sij,nj->sni", frame.rotations, points)
            + frame.translations[:, None],
        )
        z = centers[..., 2]
        is_front = z > 1e-9
        safe_z = torch.where(is_front, z, 1.0)
        rounded = torch.round(centers[..., :2] / safe_z[..., None])
        # Nearest source pixel; outside a source, its zero padding has no depth.
        sizes = frame.source_sizes
        is_inside = (
            is_front
            & (rounded[..., 0] >= 0.0)
            & (rounded[..., 0] <= sizes[:, 0, None] - 1.0)
            & (rounded[..., 1] >= 0.0)
            & (rounded[..., 1] <= sizes[:, 1, None] - 1.0)
        )
        padded_height, padded_width = depths.shape[2:]
        grid = torch.stack(
            (
                2.0 * rounded[..., 0] / max(padded_width - 1, 1) - 1.0,
                2.0 * rounded[..., 1] / max(padded_height - 1, 1) - 1.0,
            ),
            dim=-1,
        )[:, :, None, :]
        source_depths = functional.grid_sample(
            depths, grid, mode="nearest", padding_mode="zeros", align_corners=True
        )[:, 0, :, 0]
        is_inside &= source_depths > 0.0
        homogeneous = torch.cat((rounded, torch.ones_like(rounded[..., :1])), dim=-1)
        source_points = source_depths[..., None] * torch.einsum(
            "sij,snj->sni", self.inverse_source_matrices, homogeneous
        )
        back = torch.einsum(
            "sji,snj->sni", frame.rotations, source_points - frame.translations[:, None]
        )
        projected = back @ frame.matrix.T
        back_z = projected[..., 2]
        is_back_front = back_z > 1e-9
        safe_back_z = torch.where(is_back_front, back_z, 1.0)
        error = torch.sqrt(
            torch.sum(
                (projected[..., :2] / safe_back_z[..., None] - pixels[None, :, :2])
                ** 2,
                dim=-1,
            )
        )
        return torch.where(
            is_inside & is_back_front, torch.clamp(error, max=maximum), maximum
        )
