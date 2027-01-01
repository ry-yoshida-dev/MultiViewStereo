# tests

## Overview

Pytest suite for the `multi_view_stereo` package, on a ray-traced scene with known depths. Everything runs on the CPU; the Metal kernel is also checked where an Apple GPU is available.

## Components

| Component | Description |
|---|---|
| [textured_scene.py](textured_scene.py) | `TexturedScene`: a textured ground plane and sphere ray-traced by cameras on an arc, of any camera model, with true depths and sparse points |
| [test_settings.py](test_settings.py) | Both ends of every range of the settings, and the offsets of a patch |
| [test_depth_map.py](test_depth_map.py) | Filtering by cost, refused depths, and read-only copies |
| [test_device.py](test_device.py) | Choice of the best device and the errors of missing ones |
| [test_scene.py](test_scene.py) | Validation of views, their image types, sparse points, and scenes |
| [test_undistortion.py](test_undistortion.py) | Pinhole pass-through, distorted and skewed cameras rendered as pinhole cameras, gray, float, and byte images, the image border, refused views, and scaling of the camera matrix, the valid pixels, and their average |
| [test_view_selection.py](test_view_selection.py) | Source views by sparse points and by grids, a structure without observations, pair scores against a direct sum, depth ranges, views without one, and validation |
| [test_patch_match.py](test_patch_match.py) | Settings, propagation patterns, patch weights and border samples, the true plane costing least, both kernels against double precision, source groups, view weighting, depth recovery, reprojection errors of true depths and at depth edges, geometric consistency, repeatability, and independence of the chunk size |
| [test_fusion.py](test_fusion.py) | Fusion of true depth maps onto the surfaces by median and mean, each pixel in one point, normal and cost checks, the view count, mismatched inputs, bounded memory, rejected tables, and PLY output |
| [test_dense_reconstructor.py](test_dense_reconstructor.py) | The whole pipeline, image scaling, depth ranges without sparse points over two geometric rounds, views without shared points, and devices |
