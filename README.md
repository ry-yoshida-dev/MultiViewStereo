# MultiViewStereo

## Overview

MultiViewStereo reconstructs dense point clouds from calibrated images, such as the cameras and sparse points of a structure-from-motion reconstruction. Images of any camera model of [CameraParameter](https://github.com/ry-yoshida-dev/CameraParameter) are rendered as pinhole images; every view gets the source views that see its points at the best triangulation angles and a depth range from the sparse points; PatchMatch stereo estimates a depth and normal per pixel, with the adaptive checkerboard propagation and the multi-hypothesis view selection of ACMH, then refines it with the geometric consistency of the depth maps of the other views, as ACMM does; consistent depths are fused into points with normals and colors, as COLMAP fuses them, each source pixel joining at most one point.

It runs on PyTorch, on CUDA, Apple GPUs, or the CPU. On Apple GPUs the matching cost runs in one fused Metal kernel, which evaluates a hypothesis in a source in registers, several times faster than tensor operations; elsewhere it runs as batched tensor operations. Both compute the weighted NCC about shifted moments, which keeps it accurate in single precision.

| Choice | Options (default first) |
|---|---|
| `Device` | `AUTO`, `CPU`, `CUDA`, `MPS` |
| `MatchingCost` | `BILATERAL_NCC` (bilaterally weighted NCC), `NCC` |
| `ViewWeighting` | `MULTI_HYPOTHESIS` (ACMH's joint view selection), `BEST_K` (mean of the best views) |
| `PropagationPattern` | `ADAPTIVE_CHECKERBOARD` (ACMH's), `FIXED_CHECKERBOARD` (Gipuma's) |
| `KernelBackend` | `AUTO`, `TENSOR`, `METAL` |
| `FusedPointEstimate` | `MEDIAN` (COLMAP's), `MEAN` |

## Installation

```bash
pip install git+https://github.com/ry-yoshida-dev/MultiViewStereo.git
```

PyTorch comes from PyPI, which on Linux is the CUDA build. This repository's own uv environment takes the CPU build on Linux for its tests.

## Usage

Reconstruct a scene from images, their cameras, and sparse points:

```python
from multi_view_stereo import (
    DenseReconstructor,
    ReconstructionParameters,
    SparseStructure,
    StereoScene,
    StereoView,
)

# pairs: (image, camera): (H, W, 3) uint8 arrays and their SingleCameraParameter
views = [StereoView(image=image, camera=camera) for image, camera in pairs]
sparse = SparseStructure(
    points=points,  # (P, 3) world points
    image_indices=image_indices,  # observation k: image image_indices[k]
    point_indices=point_indices,  # sees point point_indices[k]
)
scene = StereoScene(views=views, sparse=sparse)
reconstructor = DenseReconstructor(ReconstructionParameters(image_scale=0.5))
result = reconstructor.reconstruct(scene)
result.point_cloud.write_ply("dense.ply")
result.depth_maps[0].depth  # (H, W) depths of the first view, at half resolution
```

`reconstruct` also takes a callback that receives the finished and total steps after every depth map and after the fusion, to show progress. Without sparse points, give `StereoScene` the `depth_ranges` of the views, (N, 2), and the source views are chosen by a grid of points at the geometric middle of each range. A view that shares no sparse points with another, or observes too few to bound its depths, gets an empty depth map. Each stage can be run alone: `PinholeUndistorter` renders a view as a pinhole camera, `SourceViewSelector` and `DepthRangeEstimator` prepare the views, `PatchMatchStereo` estimates the depth map of one `ReferenceFrame`, and `DepthMapFuser` fuses depth maps into a `PointCloud`.
