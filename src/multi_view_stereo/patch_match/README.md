# patch_match

## Overview

PatchMatch stereo: random plane hypotheses per pixel improved by checkerboard propagation and refinement, scored by the weighted NCC in the source views and, in a second stage, by the geometric consistency of their depth maps.

## Components

| Component | Description |
|---|---|
| [patch_match_stereo.py](patch_match_stereo.py) | `PatchMatchStereo`: estimates the depth map of one reference view |
| [parameters.py](parameters.py) | `PatchMatchParameters`: settings, with ACMH's and ACMM's defaults |
| [reference_frame.py](reference_frame.py) | `ReferenceFrame`: a reference view and its sources as tensors |
| [patch_cost.py](patch_cost.py) | `PatchCost`: photometric and geometric costs of plane hypotheses |
| [photometric_kernel.py](photometric_kernel.py) | `PhotometricKernel`: interface of the weighted NCC evaluation |
| [photometric_kernels/](photometric_kernels/README.md) | Tensor and Metal implementations of the photometric kernel |
| [kernel_backend.py](kernel_backend.py) | `KernelBackend`: which photometric kernel runs |
| [view_aggregator.py](view_aggregator.py) | `ViewAggregator`: view weights and the cost of a hypothesis over its views |
| [plane_state.py](plane_state.py) | `PlaneState`: the planes and costs of every pixel and the random streams |
| [refinement_draws.py](refinement_draws.py) | `RefinementDraws`: the random numbers of one refinement pass, independent of the chunk size |
| [matching_cost.py](matching_cost.py) | `MatchingCost`: weighting of the samples of a patch |
| [view_weighting.py](view_weighting.py) | `ViewWeighting`: how the view costs of a hypothesis make one cost |
| [propagation_pattern.py](propagation_pattern.py) | `PropagationPattern`: the neighbors that offer hypotheses |
