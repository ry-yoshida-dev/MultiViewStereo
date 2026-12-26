from __future__ import annotations

from enum import Enum

import torch

from .photometric_kernel import PhotometricKernel
from .photometric_kernels import MetalPhotometricKernel, TensorPhotometricKernel


class KernelBackend(Enum):
    """
    Which implementation evaluates the photometric cost.

    Both compute the same costs, up to floating-point rounding.

    Attributes
    ----------
    AUTO : KernelBackend
        The fused Metal kernel on an MPS device, tensor operations elsewhere.
        The default.
    TENSOR : KernelBackend
        Tensor operations, on any device.
    METAL : KernelBackend
        One fused Metal kernel, on MPS devices only.
    """

    AUTO = "auto"
    TENSOR = "tensor"
    METAL = "metal"

    def build(self, device: torch.device) -> PhotometricKernel:
        """
        Return the kernel for ``device``.

        Parameters
        ----------
        device : torch.device
            Compute device.

        Raises
        ------
        ValueError
            If ``METAL`` is asked for on a device other than MPS.
        """
        match self:
            case KernelBackend.AUTO:
                backend = (
                    KernelBackend.METAL
                    if device.type == "mps"
                    else KernelBackend.TENSOR
                )
                return backend.build(device)
            case KernelBackend.TENSOR:
                return TensorPhotometricKernel()
            case KernelBackend.METAL:
                if device.type != "mps":
                    raise ValueError(
                        f"Invalid kernel backend: METAL runs on MPS, not {device}."
                    )
                return MetalPhotometricKernel()
