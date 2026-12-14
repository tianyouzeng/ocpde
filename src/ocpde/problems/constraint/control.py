from .base import Constraint

from collections.abc import Sequence
import numpy as np
from numpy.typing import NDArray
from ...utils.vector import as_vector


class ControlConstraint(Constraint):
    '''
    Pointwise box constraint on a stacked (multi-block) discrete control.

    Parameters
    ----------
    lower_bounds, upper_bounds : sequence of NDArray
        One bound vector per control block.  Each pair must have matching
        length and lower_bound <= upper_bound entrywise.
    '''

    def __init__(
        self,
        lower_bounds: Sequence[NDArray],
        upper_bounds: Sequence[NDArray],
    ):
        lower_list = [as_vector(lb) for lb in lower_bounds]
        upper_list = [as_vector(ub) for ub in upper_bounds]
        if len(lower_list) == 0:
            raise ValueError("ControlConstraint requires at least one block.")
        if len(lower_list) != len(upper_list):
            raise ValueError(
                "lower_bounds and upper_bounds must have the same number of blocks."
            )

        block_sizes: list[int] = []
        for k, (lb, ub) in enumerate(zip(lower_list, upper_list)):
            if lb.shape[0] != ub.shape[0]:
                raise ValueError(
                    f"block {k}: lower_bound has length {lb.shape[0]} but "
                    f"upper_bound has length {ub.shape[0]}."
                )
            if (lb > ub).any():
                raise ValueError(
                    f"block {k}: lower_bound must be <= upper_bound entrywise."
                )
            block_sizes.append(int(lb.shape[0]))

        self._lower_blocks: tuple[NDArray, ...] = tuple(lower_list)
        self._upper_blocks: tuple[NDArray, ...] = tuple(upper_list)
        self.block_sizes: tuple[int, ...] = tuple(block_sizes)
        self.lower_bound: NDArray = (
            np.concatenate(lower_list) if len(lower_list) > 1 else lower_list[0].copy()
        )
        self.upper_bound: NDArray = (
            np.concatenate(upper_list) if len(upper_list) > 1 else upper_list[0].copy()
        )

    @property
    def num_blocks(self) -> int:
        return len(self.block_sizes)

    @property
    def total_size(self) -> int:
        return int(self.lower_bound.shape[0])

    @property
    def block_starts(self) -> tuple[int, ...]:
        starts: list[int] = []
        offset = 0
        for n_c_k in self.block_sizes:
            starts.append(offset)
            offset += n_c_k
        return tuple(starts)

    def split(self, vec: NDArray) -> list[NDArray]:
        '''Split a concatenated control-DOF vector back into per-block pieces.'''
        v = as_vector(vec)
        if v.shape[0] != self.total_size:
            raise ValueError(
                f"vector length {v.shape[0]} does not match total control size "
                f"{self.total_size}."
            )
        out: list[NDArray] = []
        offset = 0
        for n_c_k in self.block_sizes:
            out.append(v[offset:offset + n_c_k])
            offset += n_c_k
        return out

