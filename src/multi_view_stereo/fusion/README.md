# fusion

## Overview

Fusion of depth maps into points where several views agree in depth, reprojection, and normal.

## Components

| Component | Description |
|---|---|
| [depth_map_fuser.py](depth_map_fuser.py) | `DepthMapFuser`: merges the consistent pixels of the source views into each point, each pixel into one point only |
| [fusion_parameters.py](fusion_parameters.py) | `FusionParameters`: consistency thresholds, COLMAP's, and how points are made |
| [fused_point_estimate.py](fused_point_estimate.py) | `FusedPointEstimate`: median or mean of the agreeing pixels |
| [point_cloud.py](point_cloud.py) | `PointCloud`: points with normals, colors, and view counts, written as PLY |
