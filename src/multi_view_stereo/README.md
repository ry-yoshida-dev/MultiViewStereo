# multi_view_stereo

## Overview

Dense reconstruction from calibrated images: pinhole rendering, view selection, PatchMatch depth estimation, and depth fusion.

## Components

| Component | Description |
|---|---|
| [scene/](scene/README.md) | The calibrated images and sparse points to reconstruct |
| [undistortion/](undistortion/README.md) | Pinhole rendering of images of any camera model |
| [view_selection/](view_selection/README.md) | Source views and depth ranges of each view |
| [patch_match/](patch_match/README.md) | PatchMatch stereo: depth and normal maps |
| [fusion/](fusion/README.md) | Fusion of depth maps into a point cloud |
| [dense_reconstructor.py](dense_reconstructor.py) | `DenseReconstructor`: the whole pipeline |
| [reconstruction_parameters.py](reconstruction_parameters.py) | `ReconstructionParameters`: settings of every stage |
| [reconstruction_result.py](reconstruction_result.py) | `ReconstructionResult`: pinhole views, source views, depth maps, and the point cloud |
| [depth_map.py](depth_map.py) | `DepthMap`: depth, normal, and cost of every pixel of a view |
| [device.py](device.py) | `Device`: the PyTorch device to compute on |
