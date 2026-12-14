"""Space-time structural descriptor for stacked time-dependent OC problems.

A :class:`SpaceTimeLayout` carries the (time x space) bookkeeping that the
flat solver vectors otherwise hide: the number of time slabs ``n_t``, the
per-slab spatial state size ``n_space``, the per-control spatial sizes, the
backward-Euler time grid and step ``tau``, and (optionally) the free-DOF
coordinates.  It is the object that ``TDPDELinear.discretize``
hands back so downstream code can reshape a flat state / control vector into
``(n_t, n_space)`` grids and slice out a single time step.

The layout is a pure descriptor: it never owns matrices and is consumed only
at the *output* boundary (post-processing, ``SolverResult``); the solvers
keep operating on flat 1-D vectors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from collections.abc import Callable


@dataclass(frozen=True)
class SpaceTimeLayout:
    """Flat <-> (time x space) bookkeeping for a stacked parabolic problem.

    Parameters
    ----------
    n_t : int
        Number of time slabs.
    n_space : int
        State DOFs per slab (``num_state_dof = n_t * n_space``).
    control_space_sizes : tuple[int, ...]
        Per-control spatial size ``m_k`` (``n_space`` for a distributed
        control, ``1`` for a scalar boundary control, ...).  Each physical
        control occupies a block of size ``n_t * m_k`` in the concatenated
        control vector, time-major inside.
    time_grid : NDArray
        Slab times ``t_n`` (backward Euler: ``t_n = n*tau`` for
        ``n = 1, ..., n_t``).
    tau : float
        Uniform time step.
    free_coords : NDArray, optional
        Free-DOF coordinates ``(n_space, gdim)`` (row-major), used by
        :meth:`nodal_interpolation` to stack space-time fields for targets
        and exact-solution comparisons.
    """

    n_t: int
    n_space: int
    control_space_sizes: tuple[int, ...]
    time_grid: NDArray
    tau: float
    free_coords: Optional[NDArray] = None

    # ------------------------------------------------------------------
    # Sizes / offsets
    # ------------------------------------------------------------------
    @property
    def num_state_dof(self) -> int:
        return int(self.n_t * self.n_space)

    @property
    def control_block_sizes(self) -> tuple[int, ...]:
        """Per-control concatenated block sizes ``(n_t*m_1, ..., n_t*m_K)``."""
        return tuple(int(self.n_t * m) for m in self.control_space_sizes)

    @property
    def control_block_starts(self) -> tuple[int, ...]:
        starts: list[int] = []
        offset = 0
        for size in self.control_block_sizes:
            starts.append(offset)
            offset += size
        return tuple(starts)

    @property
    def num_control_dof(self) -> int:
        return int(sum(self.control_block_sizes))

    # ------------------------------------------------------------------
    # State reshape / slicing (time-major:  index = n*n_space + i)
    # ------------------------------------------------------------------
    def state_to_grid(self, y_flat: NDArray) -> NDArray:
        """Reshape a flat state vector into ``(n_t, n_space)`` (time-major)."""
        y = np.asarray(y_flat).reshape(-1)
        if y.shape[0] != self.num_state_dof:
            raise ValueError(
                f"state length {y.shape[0]} != num_state_dof {self.num_state_dof}."
            )
        return y.reshape(self.n_t, self.n_space)

    def state_from_grid(self, y_grid: NDArray) -> NDArray:
        """Flatten a ``(n_t, n_space)`` state grid back to a 1-D vector."""
        g = np.asarray(y_grid)
        if g.shape != (self.n_t, self.n_space):
            raise ValueError(
                f"state grid shape {g.shape} != ({self.n_t}, {self.n_space})."
            )
        return g.reshape(-1)

    def state_at(self, y_flat: NDArray, n: int) -> NDArray:
        """Spatial state at slab ``n`` (0-based), shape ``(n_space,)``."""
        return self.state_to_grid(y_flat)[n]

    # ------------------------------------------------------------------
    # Control reshape / slicing
    # ------------------------------------------------------------------
    def _control_block(self, u_concat: NDArray, k: int) -> NDArray:
        u = np.asarray(u_concat).reshape(-1)
        if u.shape[0] != self.num_control_dof:
            raise ValueError(
                f"control length {u.shape[0]} != num_control_dof "
                f"{self.num_control_dof}."
            )
        start = self.control_block_starts[k]
        size = self.control_block_sizes[k]
        return u[start:start + size]

    def control(self, u_concat: NDArray, k: int) -> NDArray:
        """Control block ``k`` reshaped to ``(n_t, m_k)`` (time-major)."""
        block = self._control_block(u_concat, k)
        m_k = self.control_space_sizes[k]
        return block.reshape(self.n_t, m_k)

    def control_at(self, u_concat: NDArray, k: int, n: int) -> NDArray:
        """Control block ``k`` at slab ``n`` (0-based), shape ``(m_k,)``."""
        return self.control(u_concat, k)[n]

    def controls_to_grids(self, u_concat: NDArray) -> list[NDArray]:
        """List of per-control ``(n_t, m_k)`` grids."""
        return [self.control(u_concat, k)
                for k in range(len(self.control_space_sizes))]

    def controls_to_stacked(self, u_concat: NDArray) -> NDArray:
        """Stack all controls into ``(K, n_t, m)``.  Requires equal ``m_k``."""
        sizes = set(self.control_space_sizes)
        if len(sizes) != 1:
            raise ValueError(
                "controls_to_stacked requires all controls to share the same "
                f"spatial size; got {self.control_space_sizes}.  Use "
                "controls_to_grids() for mixed sizes."
            )
        return np.stack(self.controls_to_grids(u_concat), axis=0)

    # ------------------------------------------------------------------
    # Space-time field stacking (targets / exact solutions)
    # ------------------------------------------------------------------
    def nodal_interpolation(
        self, func: Callable[[NDArray, float], NDArray]
    ) -> NDArray:
        """Stack ``func(free_coords, t_n)`` over the time grid into a flat vector.

        ``func`` receives row-major free-DOF coordinates ``(n_space, gdim)``
        and a scalar time, returning an ``(n_space,)`` (or broadcastable)
        array.
        """
        if self.free_coords is None:
            raise ValueError(
                "SpaceTimeLayout.nodal_interpolation requires free_coords; "
                "none were attached at discretize() time."
            )
        out = np.zeros(self.num_state_dof, dtype=np.float64)
        for n, t_n in enumerate(self.time_grid):
            out[n * self.n_space:(n + 1) * self.n_space] = np.asarray(
                func(self.free_coords, float(t_n))
            ).reshape(-1)
        return out

    def terminal_nodal(
        self, func_spatial: NDArray
    ) -> NDArray:
        """Embed a spatial field into the *terminal* slab only (zeros elsewhere).

        ``func_spatial`` is an ``(n_space,)`` array (e.g. a terminal target
        ``y_d(x)``); the result is a flat space-time vector that is zero on
        every slab except the last.
        """
        v = np.asarray(func_spatial).reshape(-1)
        if v.shape[0] != self.n_space:
            raise ValueError(
                f"terminal field length {v.shape[0]} != n_space {self.n_space}."
            )
        out = np.zeros(self.num_state_dof, dtype=np.float64)
        out[(self.n_t - 1) * self.n_space:] = v
        return out
