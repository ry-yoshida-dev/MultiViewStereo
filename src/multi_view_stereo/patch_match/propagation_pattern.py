from __future__ import annotations

from enum import Enum


class PropagationPattern(Enum):
    """
    Which neighbors of a pixel offer their hypotheses in checkerboard propagation.

    Pixels are colored as a checkerboard and each half updates at once from
    neighbors of the other color, at odd Manhattan distances, which makes the
    update parallel (Galliani et al., 2015).

    Attributes
    ----------
    ADAPTIVE_CHECKERBOARD : PropagationPattern
        ACMH's adaptive checkerboard sampling (Xu and Tao, 2019): four
        V-shaped areas of 7 near neighbors and four strips of 11 far ones, one
        per direction, each offering its neighbor of lowest cost, which reaches
        far into textureless areas while staying local where texture is rich.
        The default.
    FIXED_CHECKERBOARD : PropagationPattern
        Gipuma's eight fixed neighbors, at distances 1 and 5 along the axes:
        cheaper per candidate, but slower to spread good hypotheses.
    """

    ADAPTIVE_CHECKERBOARD = "adaptive_checkerboard"
    FIXED_CHECKERBOARD = "fixed_checkerboard"

    def regions(self) -> tuple[tuple[tuple[int, int], ...], ...]:
        """
        Return the (row, column) offsets of each area, each area offering one hypothesis.

        Every offset has an odd Manhattan distance, so it lies on the other color.
        """
        directions = ((-1, 0), (1, 0), (0, -1), (0, 1))
        match self:
            case PropagationPattern.ADAPTIVE_CHECKERBOARD:
                areas: list[tuple[tuple[int, int], ...]] = []
                for row, column in directions:
                    # The V opens away from the pixel: at depth k along the
                    # direction, offsets of k - 1 to either side.
                    v_shape = [(row, column)]
                    for depth in range(2, 5):
                        side = depth - 1
                        v_shape.append(
                            (row * depth + column * side, column * depth + row * side)
                        )
                        v_shape.append(
                            (row * depth - column * side, column * depth - row * side)
                        )
                    areas.append(tuple(v_shape))
                for row, column in directions:
                    areas.append(
                        tuple(
                            (row * distance, column * distance)
                            for distance in range(3, 25, 2)
                        )
                    )
                return tuple(areas)
            case PropagationPattern.FIXED_CHECKERBOARD:
                return tuple(
                    ((row * distance, column * distance),)
                    for distance in (1, 5)
                    for row, column in directions
                )
