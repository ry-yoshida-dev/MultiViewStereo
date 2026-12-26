# undistortion

## Overview

Images of any camera model rendered as seen by pinhole cameras, which the plane-induced homographies of PatchMatch need.

## Components

| Component | Description |
|---|---|
| [pinhole_undistorter.py](pinhole_undistorter.py) | `PinholeUndistorter`: resamples an image through its camera model into a pinhole camera with the same focal lengths and principal point |
| [pinhole_view.py](pinhole_view.py) | `PinholeView`: the gray and color pinhole images, their valid pixels, the camera matrix, and the pose, scalable with antialiasing |
