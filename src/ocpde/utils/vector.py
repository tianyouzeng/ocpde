from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

def as_vector(
    value: NDArray,
) -> NDArray:
    """Return ``value`` as a 1-D float vector.

    Accepted input shapes are ``(N,)``, ``(N, 1)``, and ``(1, N)``.
    """
    array = np.asarray(value, dtype=np.float64)

    if array.ndim == 1 or (array.ndim == 2 and 1 in array.shape):
        array = array.reshape(-1)
    else:
        raise ValueError(
            f"Expected shape (N,), (N, 1), or (1, N); got {array.shape}."
        )

    return array
