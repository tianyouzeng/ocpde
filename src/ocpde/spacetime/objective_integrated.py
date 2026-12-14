"""Time integration of a general per-slab objective.

:class:`TimeIntObjective` lifts spatial (single-slab) objectives
``J_n(y_n, u_n)`` -- each modeled by a general :class:`Objective`
on the per-slab spaces ``(n_space, sum_k m_k)`` -- to the stacked space-time
objective

    J_st(y, u) = sum_n  w_n J_n(y_n, u_n),        n = 1, ..., n_t,

the discrete counterpart of ``int_0^T J(y(t), u(t)) dt``.  The lifted object
*is* an :class:`Objective` on the stacked DOF spaces: value,
gradients, Hessian blocks, lumped diagonals, and the lumped Hessian
preconditioner are all derived from the slab callables, so any J expressible
as an ``Objective`` (non-quadratic, with cross terms, with
y/u-dependent Hessians, ...) integrates in time.

Conventions
-----------
* Default weights ``w_n = 1`` follow the library's stacked convention: the
  discrete objective is ``1/tau`` times the physical time integral, matching
  the ``1/tau``-scaled stacked state equation (the common factor cancels in
  the optimality system).  Pass ``time_weights=tau*ones`` for the physical
  quadrature values.
* Stacked layout: the state is slab-major (``y = [y_1; ...; y_{n_t}]``);
  each control block ``k`` occupies a contiguous range of size ``n_t*m_k``,
  slab-major inside (see :class:`SpaceTimeLayout`).  A slab objective sees
  the slab control ``u_n = [u_{1,n}; ...; u_{K,n}]`` (blocks concatenated);
  the lift handles the block-major <-> slab-major permutation internally.
* Hessian caching: when every slab reports ``is_obj_hess_const``, the stacked
  Hessian blocks are assembled once at construction (which also validates the
  slab dimensions); otherwise they are reassembled at each evaluation point.
* ``obj_hess_*_lump`` / ``obj_hess_precond`` are provided iff *every* slab
  provides them (the per-slab preconditioner solves are rescaled by
  ``1/w_n``).
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from collections.abc import Callable

from ..problems.objective.base import Objective
from ..utils.vector import as_vector
from ._control_perm import build_control_permutation
from .layout import SpaceTimeLayout


SlabObjectiveSpec = Union[
    Objective,
    Sequence[Objective],
    Callable[[float], Objective],
]


class TimeIntObjective(Objective):
    """Stacked time integration ``sum_n w_n J_n(y_n, u_n)`` of general
    per-slab :class:`Objective` functionals (see module docstring).

    Parameters
    ----------
    layout : SpaceTimeLayout
        Supplies ``n_t``, ``n_space``, the per-control spatial sizes
        ``m_k``, and the time grid.
    slab_objective : the per-slab functional ``J_n``, one of
        * a single ``Objective`` -- time-homogeneous J, reused for
          every slab;
        * a callable ``t -> Objective`` -- evaluated once per slab
          at the grid times ``t_n`` (time-dependent data such as a moving
          target enter through the returned objects);
        * a sequence of ``n_t`` ``Objective`` instances.
        Each slab objective must live on the per-slab spaces
        ``(n_space, sum_k m_k)``.
    time_weights : optional length-``n_t`` quadrature weights ``w_n``
        (default all ones -- the library's ``1/tau``-scaled convention).
    """

    def __init__(
        self,
        layout: SpaceTimeLayout,
        slab_objective: SlabObjectiveSpec,
        time_weights: Optional[npt.NDArray] = None,
    ):
        n_t = int(layout.n_t)
        n_space = int(layout.n_space)
        m_sizes = tuple(int(m) for m in layout.control_space_sizes)
        m_slab = int(sum(m_sizes))
        n_state = n_t * n_space
        n_ctrl = n_t * m_slab

        # ---------------- resolve the per-slab objectives ----------------
        if isinstance(slab_objective, Objective):
            slabs = [slab_objective] * n_t
        elif callable(slab_objective):
            slabs = [slab_objective(float(t)) for t in layout.time_grid]
        else:
            slabs = list(slab_objective)
            if len(slabs) != n_t:
                raise ValueError(
                    f"slab_objective sequence must have n_t ({n_t}) entries; "
                    f"got {len(slabs)}."
                )
        for n, slab in enumerate(slabs):
            if not isinstance(slab, Objective):
                raise TypeError(
                    f"slab objective for slab {n} is {type(slab).__name__}, "
                    f"expected an Objective."
                )

        if time_weights is None:
            w = np.ones(n_t, dtype=np.float64)
        else:
            w = as_vector(time_weights).astype(np.float64, copy=True)
            if w.shape[0] != n_t:
                raise ValueError(
                    f"time_weights length {w.shape[0]} != n_t ({n_t})."
                )

        # ------- block-major (global) <-> slab-major control permutation -------
        cp = build_control_permutation(n_t, m_sizes)
        perm_mat = cp.perm_mat
        _gather_control = cp.gather
        _scatter_control = cp.scatter

        def _slab_parts(y: npt.NDArray, u: npt.NDArray):
            y_vec = as_vector(y)
            u_vec = as_vector(u)
            if y_vec.shape[0] != n_state:
                raise ValueError("state length must match num_state_dof.")
            if u_vec.shape[0] != n_ctrl:
                raise ValueError("control length must match num_control_dof.")
            return (y_vec.reshape(n_t, n_space),
                    _gather_control(u_vec).reshape(n_t, m_slab))

        # ---------------- value and gradients ----------------
        def obj(y: npt.NDArray, u: npt.NDArray) -> float:
            y2, u2 = _slab_parts(y, u)
            return float(sum(
                w[n] * slabs[n].obj(y2[n], u2[n]) for n in range(n_t)))

        def obj_grad_state(y: npt.NDArray, u: npt.NDArray) -> npt.NDArray:
            y2, u2 = _slab_parts(y, u)
            out = np.empty((n_t, n_space), dtype=np.float64)
            for n in range(n_t):
                out[n] = w[n] * as_vector(
                    slabs[n].obj_grad_state(y2[n], u2[n]))
            return out.reshape(-1)

        def obj_grad_control(y: npt.NDArray, u: npt.NDArray) -> npt.NDArray:
            y2, u2 = _slab_parts(y, u)
            out = np.empty((n_t, m_slab), dtype=np.float64)
            for n in range(n_t):
                out[n] = w[n] * as_vector(
                    slabs[n].obj_grad_control(y2[n], u2[n]))
            return _scatter_control(out.reshape(-1))

        # ---------------- Hessian blocks ----------------
        def _check_shape(mat, shape, name, n):
            if mat.shape != shape:
                raise ValueError(
                    f"slab {n}: {name} has shape {mat.shape}, expected "
                    f"{shape} -- slab objectives must live on the per-slab "
                    f"spaces (n_space={n_space}, sum_k m_k={m_slab})."
                )

        def _hess_yy(y: npt.NDArray, u: npt.NDArray):
            y2, u2 = _slab_parts(y, u)
            blocks = []
            for n in range(n_t):
                mat = sp.csr_matrix(slabs[n].obj_hess_state_state(y2[n], u2[n]))
                _check_shape(mat, (n_space, n_space), "obj_hess_state_state", n)
                blocks.append(w[n] * mat)
            return sp.block_diag(blocks, format="csr")

        def _hess_uu(y: npt.NDArray, u: npt.NDArray):
            y2, u2 = _slab_parts(y, u)
            blocks = []
            for n in range(n_t):
                mat = sp.csr_matrix(
                    slabs[n].obj_hess_control_control(y2[n], u2[n]))
                _check_shape(mat, (m_slab, m_slab), "obj_hess_control_control", n)
                blocks.append(w[n] * mat)
            stacked = sp.block_diag(blocks, format="csr")
            if perm_mat is None:
                return stacked
            return (perm_mat.T @ stacked @ perm_mat).tocsr()

        def _hess_yu(y: npt.NDArray, u: npt.NDArray):
            y2, u2 = _slab_parts(y, u)
            blocks = []
            for n in range(n_t):
                mat = sp.csr_matrix(
                    slabs[n].obj_hess_state_control(y2[n], u2[n]))
                _check_shape(mat, (n_space, m_slab), "obj_hess_state_control", n)
                blocks.append(w[n] * mat)
            stacked = sp.block_diag(blocks, format="csr")
            if perm_mat is None:
                return stacked
            return (stacked @ perm_mat).tocsr()

        is_const = all(slab.is_obj_hess_const for slab in slabs)
        if is_const:
            # Assemble once (the slab callables ignore (y, u) by contract);
            # this also validates the slab dimensions at construction time.
            y0 = np.zeros(n_state)
            u0 = np.zeros(n_ctrl)
            hyy_const = _hess_yy(y0, u0)
            huu_const = _hess_uu(y0, u0)
            hyu_const = _hess_yu(y0, u0)
            obj_hess_state_state = lambda y, u: hyy_const
            obj_hess_control_control = lambda y, u: huu_const
            obj_hess_state_control = lambda y, u: hyu_const
        else:
            obj_hess_state_state = _hess_yy
            obj_hess_control_control = _hess_uu
            obj_hess_state_control = _hess_yu

        # ---------------- lumped diagonals (iff every slab has them) ----------------
        state_lump_fn = None
        if all(slab.obj_hess_state_state_lump is not None for slab in slabs):
            def state_lump_fn(y: npt.NDArray, u: npt.NDArray) -> npt.NDArray:
                y2, u2 = _slab_parts(y, u)
                out = np.empty((n_t, n_space), dtype=np.float64)
                for n in range(n_t):
                    out[n] = w[n] * as_vector(
                        slabs[n].obj_hess_state_state_lump(y2[n], u2[n]))
                return out.reshape(-1)

        control_lump_fn = None
        if all(slab.obj_hess_control_control_lump is not None for slab in slabs):
            def control_lump_fn(y: npt.NDArray, u: npt.NDArray) -> npt.NDArray:
                y2, u2 = _slab_parts(y, u)
                out = np.empty((n_t, m_slab), dtype=np.float64)
                for n in range(n_t):
                    out[n] = w[n] * as_vector(
                        slabs[n].obj_hess_control_control_lump(y2[n], u2[n]))
                return _scatter_control(out.reshape(-1))

        # ---------------- Hessian preconditioner (iff every slab has one) ----------------
        precond_fn = None
        if all(slab.obj_hess_precond is not None for slab in slabs):
            def precond_fn(y: npt.NDArray, u: npt.NDArray):
                y2, u2 = _slab_parts(y, u)
                solvers = [slabs[n].obj_hess_precond(y2[n], u2[n])
                           for n in range(n_t)]

                def solve(r: npt.NDArray) -> npt.NDArray:
                    r_vec = as_vector(r)
                    if r_vec.shape[0] != n_state + n_ctrl:
                        raise ValueError(
                            "objective Hessian residual has invalid length.")
                    ry2 = r_vec[:n_state].reshape(n_t, n_space)
                    ru2 = _gather_control(r_vec[n_state:]).reshape(n_t, m_slab)
                    sy = np.empty((n_t, n_space), dtype=np.float64)
                    su = np.empty((n_t, m_slab), dtype=np.float64)
                    for n in range(n_t):
                        sol = as_vector(solvers[n](
                            np.concatenate([ry2[n], ru2[n]]))) / w[n]
                        sy[n] = sol[:n_space]
                        su[n] = sol[n_space:]
                    return np.concatenate(
                        [sy.reshape(-1), _scatter_control(su.reshape(-1))])
                return solve

        super().__init__(
            obj=obj,
            obj_grad_state=obj_grad_state,
            obj_grad_control=obj_grad_control,
            obj_hess_state_state=obj_hess_state_state,
            obj_hess_control_control=obj_hess_control_control,
            obj_hess_state_control=obj_hess_state_control,
            is_obj_hess_const=is_const,
            is_obj_hess_block_diagonal=all(
                slab.is_obj_hess_block_diagonal for slab in slabs),
            obj_hess_precond=precond_fn,
            obj_hess_control_control_lump=control_lump_fn,
            obj_hess_state_state_lump=state_lump_fn,
        )

        # Snapshot for diagnostic / external use.
        self.layout = layout
        self.slab_objectives: tuple[Objective, ...] = tuple(slabs)
        self.time_weights = w
        self.num_state_dof = n_state
        self.num_control_dof = n_ctrl
        self.control_block_sizes: tuple[int, ...] = layout.control_block_sizes
