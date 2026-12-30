from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from array_type import Float32Array, Float64Array, IntegerArray, UInt8Array


@dataclass(frozen=True, eq=False)
class PointCloud:
    """
    Fused points with their normals, colors, and the number of views that agree on each.

    Parameters
    ----------
    points : Float64Array
        World points with shape (P, 3).
    normals : Float32Array
        Unit world normals with shape (P, 3).
    colors : UInt8Array
        RGB colors with shape (P, 3).
    view_counts : IntegerArray
        Views whose depth maps agree on each point, (P,).

    Raises
    ------
    ValueError
        If the shapes disagree, or a table does not have three columns.
    """

    points: Float64Array
    normals: Float32Array
    colors: UInt8Array
    view_counts: IntegerArray

    def __post_init__(self) -> None:
        """Validate the shapes and store read-only copies."""
        for table in (self.points, self.normals, self.colors):
            if np.ndim(table) > 1 and np.size(table) and np.shape(table)[-1] != 3:
                raise ValueError(
                    f"Invalid point cloud: must have shape (P, 3), got {np.shape(table)}."
                )
        points = np.array(self.points, dtype=np.float64, copy=True).reshape(-1, 3)
        normals = np.array(self.normals, dtype=np.float32, copy=True).reshape(-1, 3)
        colors = np.array(self.colors, dtype=np.uint8, copy=True).reshape(-1, 3)
        view_counts = np.array(self.view_counts, dtype=np.int64, copy=True)
        count = len(points)
        if (
            normals.shape[0] != count
            or colors.shape[0] != count
            or view_counts.shape != (count,)
        ):
            raise ValueError(
                "Invalid point cloud: one normal, color, and view count per point."
            )
        for array in (points, normals, colors, view_counts):
            array.setflags(write=False)
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "normals", normals)
        object.__setattr__(self, "colors", colors)
        object.__setattr__(self, "view_counts", view_counts)

    def __len__(self) -> int:
        """Return the number of points P."""
        return len(self.points)

    def write_ply(self, path: str | Path) -> None:
        """
        Write the points as a binary little-endian PLY file.

        Positions are written as doubles, normals as floats, and colors as bytes.

        Parameters
        ----------
        path : str or Path
            File to write.
        """
        record = np.dtype(
            [
                ("x", "<f8"),
                ("y", "<f8"),
                ("z", "<f8"),
                ("nx", "<f4"),
                ("ny", "<f4"),
                ("nz", "<f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
            ]
        )
        data = np.empty(len(self), dtype=record)
        for index, name in enumerate(("x", "y", "z")):
            data[name] = self.points[:, index]
        for index, name in enumerate(("nx", "ny", "nz")):
            data[name] = self.normals[:, index]
        for index, name in enumerate(("red", "green", "blue")):
            data[name] = self.colors[:, index]
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            + f"element vertex {len(self)}\n"
            + "property double x\nproperty double y\nproperty double z\n"
            + "property float nx\nproperty float ny\nproperty float nz\n"
            + "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            + "end_header\n"
        )
        with Path(path).open("wb") as file:
            _ = file.write(header.encode("ascii"))
            _ = file.write(data.tobytes())
