from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, IntegerArray


@dataclass(frozen=True, eq=False)
class SourceViews:
    """
    The source views chosen for each reference view, best first.

    Parameters
    ----------
    indices : Sequence[IntegerArray]
        Source views of each of the N reference views.
    scores : Sequence[Float64Array]
        Score of each source view, descending.

    Raises
    ------
    ValueError
        If the lists differ in length, an entry's indices and scores differ
        in shape, an entry names a view outside the N views, itself, or one
        view twice, or its scores are not finite and descending.
    """

    indices: Sequence[IntegerArray]
    scores: Sequence[Float64Array]

    def __post_init__(self) -> None:
        """Validate the entries and store read-only copies."""
        if len(self.indices) != len(self.scores):
            raise ValueError(
                "Invalid source views: one list of indices and scores each."
            )
        indices: list[IntegerArray] = []
        scores: list[Float64Array] = []
        count = len(self.indices)
        for reference, (entry, score) in enumerate(
            zip(self.indices, self.scores, strict=True)
        ):
            entry_array = np.array(entry, dtype=np.int64, copy=True)
            score_array = np.array(score, dtype=np.float64, copy=True)
            if entry_array.ndim != 1 or entry_array.shape != score_array.shape:
                raise ValueError("Invalid source views: indices and scores must match.")
            if np.any(
                (entry_array < 0)
                | (entry_array >= count)
                | np.equal(entry_array, reference)
            ):
                raise ValueError(
                    f"Invalid source views: those of view {reference} must be other views "
                    + f"in [0, {count})."
                )
            if len(np.unique(entry_array)) != len(entry_array):
                raise ValueError(
                    f"Invalid source views: view {reference} lists one twice."
                )
            if not np.all(np.isfinite(score_array)) or np.any(
                np.diff(score_array) > 0.0
            ):
                raise ValueError(
                    f"Invalid source views: the scores of view {reference} must descend."
                )
            entry_array.setflags(write=False)
            score_array.setflags(write=False)
            indices.append(entry_array)
            scores.append(score_array)
        object.__setattr__(self, "indices", tuple(indices))
        object.__setattr__(self, "scores", tuple(scores))

    def get_sources(self, reference: int) -> IntegerArray:
        """
        Return the source views of ``reference``, best first.

        Parameters
        ----------
        reference : int
            Reference view.
        """
        return self.indices[reference]
