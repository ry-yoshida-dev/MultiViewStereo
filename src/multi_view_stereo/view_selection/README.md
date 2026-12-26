# view_selection

## Overview

What each view is matched against: its source views, scored by the triangulation angles of the points they share, and the range of its depths.

## Components

| Component | Description |
|---|---|
| [source_view_selector.py](source_view_selector.py) | `SourceViewSelector`: scores views by MVSNet's piecewise Gaussian of the triangulation angle of shared points |
| [source_views.py](source_views.py) | `SourceViews`: the source views of every view, best first, with their scores |
| [depth_range_estimator.py](depth_range_estimator.py) | `DepthRangeEstimator`: the depth range of each view from percentiles of its sparse points, with a margin |
