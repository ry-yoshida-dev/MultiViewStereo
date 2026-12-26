# scene

## Overview

The input of a dense reconstruction: images with their cameras, and the sparse points or depth ranges that bound their depths.

## Components

| Component | Description |
|---|---|
| [stereo_view.py](stereo_view.py) | `StereoView`: one image with its calibrated camera of any model |
| [sparse_structure.py](sparse_structure.py) | `SparseStructure`: sparse points and the images that observe them |
| [stereo_scene.py](stereo_scene.py) | `StereoScene`: the views with their sparse points or depth ranges |
