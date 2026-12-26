# photometric_kernels

## Overview

Implementations of `PhotometricKernel`, which compute the same weighted NCC costs.

## Components

| Component | Description |
|---|---|
| [tensor.py](tensor.py) | `TensorPhotometricKernel`: batched tensor operations on any device |
| [metal.py](metal.py) | `MetalPhotometricKernel`: one fused Metal kernel on Apple GPUs |
| [weighted_ncc.metal](weighted_ncc.metal) | The Metal source of the fused kernel |
