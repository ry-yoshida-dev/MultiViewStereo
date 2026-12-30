# tests

## Overview

Pytest suite for the `multi_view_stereo` package, on a ray-traced scene with known depths. Everything runs on the CPU; the Metal kernel is also checked where an Apple GPU is available.

## Components

| Component | Description |
|---|---|
| [textured_scene.py](textured_scene.py) | `TexturedScene`: a textured ground plane and sphere ray-traced by cameras on an arc, of any camera model, with true depths and sparse points |
| [test_scene.py](test_scene.py) | Validation of views, their image types, sparse points, and scenes |
| [test_undistortion.py](test_undistortion.py) | Pinhole pass-through, distorted and skewed cameras rendered as pinhole cameras, gray and float images, and scaling of the camera matrix, the valid pixels, and their average |
| [test_view_selection.py](test_view_selection.py) | Source views by sparse points and by grids, a structure without observations, pair scores against a direct sum, depth ranges, views without one, and validation |
| [test_patch_match.py](test_patch_match.py) | Settings, propagation patterns, patch weights and border samples, the true plane costing least, both kernels against double precision, source groups, view weighting, depth recovery, reprojection errors of true depths and at depth edges, geometric consistency, repeatability, and independence of the chunk size |
| [test_fusion.py](test_fusion.py) | Fusion of true depth maps onto the surfaces by median and mean, each pixel in one point, normal and cost checks, the view count, bounded memory, rejected tables, and PLY output |
| [test_dense_reconstructor.py](test_dense_reconstructor.py) | The whole pipeline, image scaling, depth ranges without sparse points over two geometric rounds, views without shared points, and devices |
