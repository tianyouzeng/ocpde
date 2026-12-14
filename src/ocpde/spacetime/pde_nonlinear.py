"""User-facing semi-discrete nonlinear parabolic PDE + lowering to ``PDENonlinear``.

With ``TDPDENonlinear`` the user describes the *spatial* part of the
semi-discrete system

    lhs_mat_1 y'(t) + e(t, y(t), u(t)) = rhs_vec(t),      y(0) = initial,

as a (per-slab) :class:`PDENonlinear`, and :meth:`discretize` lowers it
via a :class:`TimeDiscretization` scheme to a plain stacked
:class:`PDENonlinear` (on the space-time DOF vectors) plus a
:class:`SpaceTimeLayout`.  The returned PDE is an ordinary
``PDENonlinear``, so every nonlinear solver consumes it unchanged
(composition, not inheritance; solvers never import spacetime).

Source convention
-----------------
The lowered backward-Euler slab equation is (1/tau scaling, time-major layout)

    (M1/tau) (y_n - y_{n-1}) + e(t_n, y_n, u_n) = f_n,

where ``e`` is ``spatial_pde.residual`` and ``f_n = rhs_vec(t_n)`` (plus the
initial-condition fold ``(M1/tau) y0`` in slab 0).  The spatial residual and
``rhs_vec`` are *additive*: put each physical source term in exactly one of
the two, or it is counted twice.  Both idioms are legal::

    # (i)  source inside the spatial residual:  rhs_vec=None
    #      residual = lambda y, u: K @ y + m*R(y) - m*u - load_vec
    # (ii) source-free spatial operator + (time-varying) forcing:  rhs_vec=load_fn
    #      residual = lambda y, u: K @ y + m*R(y) - m*u

Only the residual/Jacobian/Hessian callables and the control-space Gram/lump
data of the spatial PDE are consumed -- plus, under ``SemiImplicitEuler``, its
partial-linear records (``linear_state_op``, ``linear_control_ops``,
``rhs_vec`` and the ``nonlinear_*_fn`` remainder callables; build the slab PDE
with ``lhs_mat=...``).  The slab PDE's solver plumbing (``state_solver``,
preconditioners, ``default_solver``, ``state_newton_*``) is ignored.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import Optional, Sequence, Union

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from collections.abc import Callable

from ..preconditioners.krylov import KrylovSpatialSolver
from ..problems.pde.nonlinear import PDENonlinear
from ..utils.typing import SparseMatrix
from ._control_perm import build_control_permutation
from .bidiag import _precond_sweeps, _spatial_backends
from .layout import SpaceTimeLayout
from .pde import SourceSpec, _stack_source
from .schemes import (
    BackwardEuler, ControlCoupling, SemiImplicitEuler, SpatialOperators,
    TimeDiscretization,
)


def _same_sparse(a, b) -> bool:
    """True when two sparse matrices are the same object or numerically equal.

    Used once per discretization to detect a constant IMEX diagonal block
    ``D = M1/tau + K`` when a callable/sequence slab spec nevertheless shares
    one ``K`` across all slabs.
    """
    if a is b:
        return True
    if a.shape != b.shape:
        return False
    return (a != b).nnz == 0


# The spatial nonlinearity: a single PDENonlinear (time-homogeneous
# e), a callable ``t -> PDENonlinear`` (evaluated once per slab at
# the grid times t_n), or a sequence of exactly n_t instances.
SpatialPDESpec = Union[
    PDENonlinear,
    Sequence[PDENonlinear],
    Callable[[float], PDENonlinear],
]


class TDPDENonlinear:
    """Semi-discrete first-order-in-time nonlinear PDE (spatial residual in,
    stacked :class:`PDENonlinear` out; see module docstring).

    Parameters
    ----------
    lhs_mat_1 : the spatial operator multiplying ``y'`` (n_space x n_space, on
        free DOFs).  *Not* assumed to be a mass matrix -- it is used verbatim
        in the lowering, so to use a mass-lumped time derivative pass the
        lumped diagonal matrix here (``scipy.sparse.diags(mass_lump_diag)``).
    spatial_pde : the spatial part ``e(t, y, u)`` of the semi-discrete system,
        as a per-slab :class:`PDENonlinear` -- a single instance
        (time-homogeneous ``e``), a callable ``t -> PDENonlinear``
        (time-varying operators; evaluated once per slab at the grid times
        ``t_n``), or a sequence of exactly ``n_t`` instances.  Control-space
        Grams / lumped diagonals / block sizes ride along on these objects.
        ``spatial_pde.residual`` is the spatial *operator* part, not the
        full slab equation: the time-derivative coupling and ``rhs_vec`` are
        added by the lowering (see the source convention in the module
        docstring).
    rhs_vec : the additive discrete forcing ``f(t)``.  Either a callable
        ``t -> (n_space,)`` load, a pre-stacked array (``(n_t, n_space)`` or
        flat ``n_t*n_space``), or ``None``.  Additive on top of whatever the
        spatial residual already contains -- put each source term in exactly
        one of the two.
    initial : the free-DOF initial state ``y0`` (length n_space), or ``None``
        (zero).
    control_time_weights : optional per-block stacking weights ``w_k`` so the
        stacked control Gram is ``kron(diag(w_k), R_k)`` (per-slab specs:
        ``blkdiag_n[w_{k,n} R_{k,n}]``).  ``None`` per block means ``ones``
        ("drop tau"); pass ``scheme.time_quadrature_weights()`` for a true
        L^2(0,T) scaling (e.g. scalar boundary control).
    state_mass_lump : lumped diagonal of the *state L^2-mass* (length
        n_space), tiled across time to the stacked ``state_lump_diag``.
        Defaults to ``spatial_pde.state_lump_diag`` (validated equal across
        slabs for callable/sequence specs); pass explicitly to override.
    free_coords : optional free-DOF coordinates ``(n_space, gdim)`` attached
        to the layout for :meth:`SpaceTimeLayout.nodal_interpolation`.
    """

    def __init__(
        self,
        lhs_mat_1: SparseMatrix,
        spatial_pde: SpatialPDESpec,
        *,
        rhs_vec: SourceSpec = None,
        initial: Optional[npt.NDArray] = None,
        control_time_weights: Optional[Sequence[Optional[npt.NDArray]]] = None,
        state_mass_lump: Optional[npt.NDArray] = None,
        free_coords: Optional[npt.NDArray] = None,
    ):
        self.lhs_mat_1 = lhs_mat_1
        n_space = int(lhs_mat_1.shape[0])
        if lhs_mat_1.shape != (n_space, n_space):
            raise ValueError(f"lhs_mat_1 must be square; got {lhs_mat_1.shape}.")

        if isinstance(spatial_pde, PDENonlinear):
            if spatial_pde.num_state_dof != n_space:
                raise ValueError(
                    f"spatial_pde.num_state_dof {spatial_pde.num_state_dof} "
                    f"!= n_space {n_space} (lhs_mat_1)."
                )
        elif not callable(spatial_pde):
            spatial_pde = tuple(spatial_pde)     # sequence spec; length checked
        self.spatial_pde = spatial_pde           # at discretize (needs n_t)

        self.rhs_vec = rhs_vec
        self.initial = None if initial is None else np.asarray(
            initial, dtype=np.float64
        ).reshape(-1)
        if self.initial is not None and self.initial.shape[0] != n_space:
            raise ValueError(
                f"initial length {self.initial.shape[0]} != n_space {n_space}."
            )

        # Deliberately no truthiness on arrays: `is None` checks only.
        if state_mass_lump is None:
            self.state_mass_lump = None          # resolved from the slabs
        else:
            self.state_mass_lump = np.asarray(
                state_mass_lump, dtype=np.float64
            ).reshape(-1)
            if self.state_mass_lump.shape[0] != n_space:
                raise ValueError(
                    f"state_mass_lump length {self.state_mass_lump.shape[0]} "
                    f"!= n_space {n_space}."
                )

        self.control_time_weights = (
            None if control_time_weights is None else tuple(control_time_weights)
        )
        self.free_coords = None if free_coords is None else np.asarray(free_coords)
        self._n_space = n_space

    @property
    def n_space(self) -> int:
        return self._n_space

    # ------------------------------------------------------------------
    # Per-slab spatial PDE resolution
    # ------------------------------------------------------------------
    def _resolve_slabs(
        self, scheme: TimeDiscretization
    ) -> tuple[list[PDENonlinear], bool]:
        """Resolve the spec into ``n_t`` slabs; return ``(slabs, homogeneous)``."""
        n_t = scheme.n_t
        spec = self.spatial_pde
        if isinstance(spec, PDENonlinear):
            slabs = [spec] * n_t
            homogeneous = True
        elif callable(spec):
            slabs = [spec(float(t)) for t in scheme.time_grid]
            homogeneous = False
        else:
            slabs = list(spec)
            homogeneous = False
            if len(slabs) != n_t:
                raise ValueError(
                    f"spatial_pde sequence must have n_t ({n_t}) entries; "
                    f"got {len(slabs)}."
                )
        block_sizes0 = None
        for n, slab in enumerate(slabs):
            if not isinstance(slab, PDENonlinear):
                raise TypeError(
                    f"spatial PDE for slab {n} is {type(slab).__name__}, "
                    f"expected a PDENonlinear."
                )
            if slab.num_state_dof != self._n_space:
                raise ValueError(
                    f"spatial PDE for slab {n} has num_state_dof "
                    f"{slab.num_state_dof}, expected n_space {self._n_space}."
                )
            if block_sizes0 is None:
                block_sizes0 = slab.control_block_sizes
            elif slab.control_block_sizes != block_sizes0:
                raise ValueError(
                    f"spatial PDE for slab {n} has control_block_sizes "
                    f"{slab.control_block_sizes}, expected {block_sizes0} "
                    f"(must be identical across slabs)."
                )
        if not homogeneous and self.state_mass_lump is None:
            base = slabs[0].state_lump_diag
            for n, slab in enumerate(slabs[1:], start=1):
                if not np.array_equal(slab.state_lump_diag, base):
                    raise ValueError(
                        f"spatial PDE for slab {n} has a state_lump_diag "
                        f"different from slab 0; pass state_mass_lump= "
                        f"explicitly."
                    )
        return slabs, homogeneous

    # ------------------------------------------------------------------
    # Shared bookkeeping (control layout / Grams / lumps; scheme-agnostic)
    # ------------------------------------------------------------------
    def _common_lowering_data(self, scheme, slabs, homogeneous):
        """Control/layout bookkeeping shared by the BE and IMEX lowerings.

        Returns a namespace with the stacked scalars, the control permutation,
        the stacked control Grams / lumps, the tiled state lump, and the
        :class:`SpaceTimeLayout` -- none of which depend on how the scheme
        treats the nonlinearity (implicit vs semi-implicit).
        """
        slab0 = slabs[0]
        m_sizes = tuple(int(m) for m in slab0.control_block_sizes)
        n_blocks = len(m_sizes)
        m_slab = int(sum(m_sizes))
        n_t = scheme.n_t
        tau = scheme.tau
        n = self._n_space
        num_state_dof = n_t * n
        time_grid = np.asarray(scheme.time_grid, dtype=np.float64)

        cp = build_control_permutation(n_t, m_sizes)
        if self.control_time_weights is None:
            tw: tuple[Optional[npt.NDArray], ...] = (None,) * n_blocks
        else:
            tw = self.control_time_weights
            if len(tw) != n_blocks:
                raise ValueError(
                    f"control_time_weights must have one entry per control "
                    f"block ({n_blocks}); got {len(tw)}."
                )
        if homogeneous:
            couplings = [
                ControlCoupling(
                    spatial_op=R_k, gram=R_k, gram_lump_diag=lump_k,
                    m=m_k, time_weights=tw_k,
                )
                for R_k, lump_k, m_k, tw_k in zip(
                    slab0.mass_mat_control_space, slab0.control_lump_diags,
                    m_sizes, tw,
                )
            ]
            grams_st = [scheme.assemble_control_gram(c) for c in couplings]
            lumps_st = [scheme.assemble_control_gram_lump(c) for c in couplings]
        else:
            # Per-slab stacking: no silent slab-0 ownership of the Grams.
            grams_st = []
            lumps_st = []
            for k in range(n_blocks):
                w = tw[k]
                if w is None:
                    w = np.ones(n_t, dtype=np.float64)
                w = np.asarray(w, dtype=np.float64).reshape(-1)
                if w.shape[0] != n_t:
                    raise ValueError(
                        f"control time_weights length {w.shape[0]} != n_t {n_t}."
                    )
                grams_st.append(sp.block_diag(
                    [w[nn] * sp.csr_matrix(slabs[nn].mass_mat_control_space[k])
                     for nn in range(n_t)],
                    format="csr",
                ).tocsr())
                lumps_st.append(np.concatenate(
                    [w[nn] * np.asarray(
                        slabs[nn].control_lump_diags[k]).reshape(-1)
                     for nn in range(n_t)]
                ))
        state_lump_spatial = (
            self.state_mass_lump if self.state_mass_lump is not None
            else np.asarray(slab0.state_lump_diag, dtype=np.float64).reshape(-1)
        )
        state_lump_st = np.tile(state_lump_spatial, n_t)

        layout = SpaceTimeLayout(
            n_t=n_t,
            n_space=n,
            control_space_sizes=m_sizes,
            time_grid=time_grid,
            tau=tau,
            free_coords=self.free_coords,
        )
        return SimpleNamespace(
            m_sizes=m_sizes, n_blocks=n_blocks, m_slab=m_slab, n_t=n_t, tau=tau,
            n=n, num_state_dof=num_state_dof, time_grid=time_grid, cp=cp,
            grams_st=grams_st, lumps_st=lumps_st, state_lump_st=state_lump_st,
            layout=layout,
        )

    # ------------------------------------------------------------------
    # Per-slab spatial block solvers (forward / adjoint), shared by BE + IMEX
    # ------------------------------------------------------------------
    def _make_block_solvers(self, spatial_precond, spatial_default_solver,
                            time_grid, *, constant_diag=False):
        """Build ``(_fwd_block_solve, _adj_block_solve, backend, adjoint_backend)``.

        The two closures solve ``D x = b`` / ``D^T x = b`` exactly for a
        diagonal block ``D`` -- by a direct factor (``spatial_default_solver``)
        or by GMRES to rtol 1e-12 preconditioned by one spatial V-cycle
        (``spatial_precond``) -- and are ``None`` when neither is given.
        ``backend`` / ``adjoint_backend`` are the precond-role block solvers.

        ``constant_diag`` (IMEX with a time-homogeneous ``M1/tau + K``): each
        closure sets its block solver up once, on first use, and reuses it
        for every slab and every outer iteration (the closures persist on the
        stacked PDE).  Otherwise (backward Euler, whose diagonal
        ``M1/tau + e_y`` varies per slab and Newton step) every call sets it up.
        """
        backend, adjoint_backend = _spatial_backends(
            spatial_precond, spatial_default_solver)
        if backend is None:
            return None, None, None, None
        if spatial_default_solver is None:
            fwd_block = KrylovSpatialSolver(backend, method="gmres", maxiter=2000)
            adj_block = KrylovSpatialSolver(
                backend, method="gmres", maxiter=2000, transpose=True)
            setup = "setup"
        else:
            fwd_block, adj_block = backend, adjoint_backend
            setup = "factorization"
        _cache: dict = {}          # constant-diag one-time block setups

        def _block_solve(block, role, nn, D, b):
            state = _cache.get(role)
            if state is None:
                try:
                    state = block.set_matrix(D)
                except Exception as exc:
                    raise RuntimeError(
                        f"TDPDENonlinear {role} {setup} at slab {nn} "
                        f"(t={time_grid[nn]:g}) failed."
                    ) from exc
                if constant_diag:
                    _cache[role] = state
            return np.asarray(
                block.solve(np.reshape(b, (-1, 1)), *state)).reshape(-1)

        def _fwd_block_solve(nn, D, b):
            return _block_solve(fwd_block, "forward", nn, D, b)

        def _adj_block_solve(nn, D, b):
            return _block_solve(adj_block, "adjoint", nn, D, b)

        return _fwd_block_solve, _adj_block_solve, backend, adjoint_backend

    # ------------------------------------------------------------------
    # Semi-implicit (IMEX) Euler lowering
    # ------------------------------------------------------------------
    def _discretize_semi_implicit(
        self, scheme, common, slabs, homogeneous, *,
        spatial_precond, spatial_default_solver, install_as, adjoint_precond,
        default_solver,
    ):
        """Lower with the semi-implicit (IMEX) Euler scheme.

        The affine part ``K y - sum_k M_k u_k`` is treated implicitly at
        ``t_n`` (backward Euler on the linear operator), the nonlinear remainder
        ``e`` explicitly at the *previous* state and current control,
        ``e(t_n, y_{n-1}, u_n)``.  The stacked slab residual is

            R_n = (M1/tau)(y_n - y_{n-1}) + K y_n - sum_k M_k u_n^{(k)}
                  + e(t_n, y_{n-1}, u_n) - f_n = 0,

        so the diagonal block ``D_n = M1/tau + K`` is constant whenever all
        slabs share one ``K`` (a homogeneous single-slab spec, or a callable /
        sequence spec detected to share it) and each forward step is then a
        *single linear solve* (factor once).  The
        ``e_y`` term lands on the sub-diagonal of ``jac_state`` and the ``e_yu``
        Hessian on a super-diagonal (state ``n-1`` <-> control ``n``) block.
        """
        m_sizes = common.m_sizes
        n_blocks = common.n_blocks
        m_slab = common.m_slab
        n_t = common.n_t
        tau = common.tau
        n = common.n
        num_state_dof = common.num_state_dof
        time_grid = common.time_grid
        cp = common.cp
        grams_st = common.grams_st
        lumps_st = common.lumps_st
        state_lump_st = common.state_lump_st
        layout = common.layout

        # ---- per-slab linear split + nonlinear-remainder callables ---------
        for nn, slab in enumerate(slabs):
            if slab.linear_state_op is None:
                raise ValueError(
                    f"SemiImplicitEuler requires each spatial slab PDE to "
                    f"expose a linear state operator K (build the "
                    f"PDENonlinear with lhs_mat=...); slab {nn} has "
                    f"none.  Use BackwardEuler for a fully-nonlinear slab PDE."
                )
        K_slabs = [sp.csr_matrix(slab.linear_state_op) for slab in slabs]
        e_res = [slab.nonlinear_residual_fn for slab in slabs]
        e_jacy = [slab.nonlinear_jac_state_fn for slab in slabs]
        e_jacu = [slab.nonlinear_jac_control_fn for slab in slabs]
        hyy_fn = [slab.hess_state_state_fn for slab in slabs]
        hyu_fn = [slab.hess_state_control_fn for slab in slabs]
        huu_fn = [slab.hess_control_control_fn for slab in slabs]

        has_lin_ctrl = slabs[0].linear_control_ops is not None
        for nn, slab in enumerate(slabs):
            if (slab.linear_control_ops is not None) != has_lin_ctrl:
                raise ValueError(
                    f"SemiImplicitEuler: either every slab PDE supplies "
                    f"control_ops or none does (slab {nn} disagrees)."
                )
        if has_lin_ctrl:
            Mblocks = [[sp.csr_matrix(M) for M in slab.linear_control_ops]
                       for slab in slabs]
            Mstack = [sp.hstack(Mblocks[nn], format="csr").tocsr()
                      for nn in range(n_t)]
        else:
            Mblocks = Mstack = None

        y_init = (self.initial.copy() if self.initial is not None
                  else np.zeros(n))

        # ---- stacked linear operator + rhs (BE on the affine part) ---------
        M1 = sp.csr_matrix(self.lhs_mat_1)
        M1_over_tau = (M1 / tau).tocsr()
        M1_over_tau_T = M1_over_tau.T.tocsr()
        S = (-M1_over_tau).tocsr()
        # D is constant for a single (homogeneous) slab object or a callable /
        # sequence spec whose slabs share one K; the marching closures then
        # set D up once.
        diag_constant = homogeneous or all(
            _same_sparse(K_nn, K_slabs[0]) for K_nn in K_slabs[1:])
        if diag_constant:                 # one shared block, referenced n_t times
            D_slabs = [(M1_over_tau + K_slabs[0]).tocsr()] * n_t
        else:
            D_slabs = [(M1_over_tau + K_slabs[nn]).tocsr() for nn in range(n_t)]
        sub = sp.kron(
            sp.diags(np.ones(n_t - 1), offsets=-1,
                     shape=(n_t, n_t), format="csr"),
            S, format="csr")
        K_st = (sp.block_diag(D_slabs, format="csr") + sub).tocsr()

        src = np.array(_stack_source(self.rhs_vec, scheme, n), dtype=np.float64)
        for nn, slab in enumerate(slabs):
            if slab.rhs_vec is not None:      # additive spatial source per slab
                src[nn * n:(nn + 1) * n] += slab.rhs_vec
        rhs_full = scheme.assemble_rhs(
            source_stacked=src, initial_vec=self.initial,
            lhs_mat_1=self.lhs_mat_1, n_space=n)
        rhs2 = rhs_full.reshape(n_t, n)

        # ---- views (state time-major; control gathered to slab-major) ------
        def _control_view(u):
            u_vec = np.asarray(u, dtype=np.float64).reshape(-1)
            if u_vec.shape[0] != cp.n_ctrl:
                raise ValueError(
                    f"control length {u_vec.shape[0]} must equal "
                    f"num_control_dof {cp.n_ctrl}.")
            return cp.gather(u_vec).reshape(n_t, m_slab)

        def _views(y, u):
            y2 = np.asarray(y, dtype=np.float64).reshape(n_t, n)
            return y2, _control_view(u)

        def _yprev(y2, nn):
            return y2[nn - 1] if nn > 0 else y_init

        # ---- stacked remainder closures (partial-linear split) -------------
        # The split is always available here (every slab must expose K, and
        # the scheme's time coupling is affine): the stacked system keeps the
        # structure  K_st Y - M_st U + e(Y, U) = F  with the lagged remainder
        # e(Y, U)|_n = e_n(y_{n-1}, u_n).  The constants are assembled once
        # (K_st above; M_st,k = blkdiag of the slab M_k's) and only the
        # remainder closures are handed to the stacked PDE.
        control_ops_st = None
        if has_lin_ctrl:
            control_ops_st = [
                sp.block_diag([Mblocks[nn][k] for nn in range(n_t)],
                              format="csr").tocsr()
                for k in range(n_blocks)
            ]

        def residual_nl_st(y, u):
            y2, u2 = _views(y, u)
            e = np.empty((n_t, n), dtype=np.float64)
            for nn in range(n_t):
                e[nn] = e_res[nn](_yprev(y2, nn), u2[nn])
            return e.reshape(-1)

        any_ey = any(f is not None for f in e_jacy)
        jac_state_nl_st = None
        if any_ey:
            def jac_state_nl_st(y, u):
                # Block sub-diagonal (e_y at (y_{n-1}, u_n)): the stacked CSR
                # is concatenated directly from the per-slab CSR triplets
                # (row block nn holds slab nn's e_y at column block nn - 1).
                y2, u2 = _views(y, u)
                nrows = n_t * n
                indptr_parts = [np.zeros(n + 1, dtype=np.int64)]  # row block 0
                indices_parts, data_parts = [], []
                nnz = 0
                for nn in range(1, n_t):
                    if e_jacy[nn] is None:
                        indptr_parts.append(np.full(n, nnz, dtype=np.int64))
                        continue
                    b = sp.csr_matrix(e_jacy[nn](y2[nn - 1], u2[nn]))
                    indices_parts.append(
                        b.indices.astype(np.int64) + (nn - 1) * n)
                    data_parts.append(b.data)
                    indptr_parts.append(
                        b.indptr[1:].astype(np.int64) + nnz)
                    nnz += b.nnz
                return sp.csr_matrix(
                    (np.concatenate(data_parts) if data_parts
                     else np.empty(0, dtype=np.float64),
                     np.concatenate(indices_parts) if indices_parts
                     else np.empty(0, dtype=np.int64),
                     np.concatenate(indptr_parts)),
                    shape=(nrows, nrows))
        # else: the stacked state Jacobian is exactly K_st (jac_state=None is
        # backed by lhs_mat in the stacked PDE).

        jac_control_nl_st = None
        if any(f is not None for f in e_jacu):
            def jac_control_nl_st(y, u):
                y2, u2 = _views(y, u)
                per_slab = [
                    (list(e_jacu[nn](_yprev(y2, nn), u2[nn]))
                     if e_jacu[nn] is not None else [None] * n_blocks)
                    for nn in range(n_t)
                ]
                return [
                    sp.block_diag(
                        [(per_slab[nn][k] if per_slab[nn][k] is not None
                          else sp.csr_matrix((n, m_sizes[k])))
                         for nn in range(n_t)],
                        format="csr").tocsr()
                    for k in range(n_blocks)
                ]
        # else: jac_control=None (backed by control_ops -- a slab without
        # linear_control_ops necessarily has a nonlinear control Jacobian,
        # so control_ops_st is guaranteed non-None here).

        # Hessian blocks: synthesized iff any slab defines the callable.  The
        # state lag places e_yy at state block (n-1,n-1) [shifted diagonal],
        # e_yu at (state n-1, control n) [super-diagonal], e_uu at (n,n).
        hess_yy_st = hess_yu_st = hess_uu_st = None
        if any(f is not None for f in hyy_fn):
            def hess_yy_st(y, u, p):
                y2, u2 = _views(y, u)
                p2 = np.asarray(p, dtype=np.float64).reshape(n_t, n)
                blocks = []
                for j in range(n_t):        # state block j <- adjoint p_{j+1}
                    if j <= n_t - 2 and hyy_fn[j + 1] is not None:
                        blocks.append(sp.csr_matrix(
                            hyy_fn[j + 1](y2[j], u2[j + 1], p2[j + 1])))
                    else:
                        blocks.append(sp.csr_matrix((n, n)))
                return sp.block_diag(blocks, format="csr").tocsr()

        if any(f is not None for f in hyu_fn):
            def hess_yu_st(y, u, p):
                y2, u2 = _views(y, u)
                p2 = np.asarray(p, dtype=np.float64).reshape(n_t, n)
                grid = [[None] * n_t for _ in range(n_t)]
                for nn in range(n_t):
                    grid[nn][nn] = sp.csr_matrix((n, m_slab))   # size anchor
                for nn in range(1, n_t):    # rows state n-1, cols control n
                    if hyu_fn[nn] is not None:
                        grid[nn - 1][nn] = sp.csr_matrix(
                            hyu_fn[nn](y2[nn - 1], u2[nn], p2[nn]))
                stacked = sp.bmat(grid, format="csr")   # slab-major control cols
                if cp.perm_mat is None:
                    return stacked.tocsr()
                return (stacked @ cp.perm_mat).tocsr()

        if any(f is not None for f in huu_fn):
            def hess_uu_st(y, u, p):
                y2, u2 = _views(y, u)
                p2 = np.asarray(p, dtype=np.float64).reshape(n_t, n)
                blocks = []
                for nn in range(n_t):       # control block n, e at (y_{n-1},u_n)
                    if huu_fn[nn] is not None:
                        blocks.append(sp.csr_matrix(
                            huu_fn[nn](_yprev(y2, nn), u2[nn], p2[nn])))
                    else:
                        blocks.append(sp.csr_matrix((m_slab, m_slab)))
                stacked = sp.block_diag(blocks, format="csr")
                if cp.perm_mat is None:
                    return stacked.tocsr()
                return (cp.perm_mat.T @ stacked @ cp.perm_mat).tocsr()

        # Hessian lumps (precond-only).  H_yu is super-diagonal => its aligned
        # diagonal is ~0, so no yu lump is provided.  H_yy is shifted, H_uu
        # block-diagonal (both use the previous-state / next-adjoint pairing).
        hess_yy_lump_st = hess_uu_lump_st = None
        if all(s.hess_state_state_lump_fn is not None for s in slabs):
            def hess_yy_lump_st(y, u, p):
                y2, u2 = _views(y, u)
                p2 = np.asarray(p, dtype=np.float64).reshape(n_t, n)
                out = np.zeros((n_t, n), dtype=np.float64)
                for j in range(n_t - 1):
                    out[j] = slabs[j + 1].hess_state_state_lump_fn(
                        y2[j], u2[j + 1], p2[j + 1])
                return out.reshape(-1)

        if all(s.hess_control_control_lump_fn is not None for s in slabs):
            def hess_uu_lump_st(y, u, p):
                y2, u2 = _views(y, u)
                p2 = np.asarray(p, dtype=np.float64).reshape(n_t, n)
                out = np.empty((n_t, m_slab), dtype=np.float64)
                for nn in range(n_t):
                    out[nn] = slabs[nn].hess_control_control_lump_fn(
                        _yprev(y2, nn), u2[nn], p2[nn])
                return cp.scatter(out.reshape(-1))

        # ---- marching closures (no Newton) ---------------------------------
        (_fwd, _adj, backend, adjoint_backend) = self._make_block_solvers(
            spatial_precond, spatial_default_solver, time_grid,
            constant_diag=diag_constant)

        state_solver = lin_solver = adj_solver = None
        precond_obj = adjoint_precond_obj = None

        if _fwd is not None and install_as in ("solver", "both"):

            def state_solver_st(u, y0=None, tol=None, max_iter=None):
                """IMEX forward march: one linear solve per step (no Newton).

                ``y0``/``tol``/``max_iter`` are accepted but unused -- the
                semi-implicit step is exact and linear.
                """
                u2 = _control_view(u)
                out = np.empty((n_t, n), dtype=np.float64)
                y_prev = y_init.copy()
                for nn in range(n_t):
                    c = rhs2[nn].copy()
                    if nn > 0:
                        c = c + M1_over_tau @ y_prev
                    c = c - np.asarray(e_res[nn](y_prev, u2[nn])).reshape(-1)
                    if Mstack is not None:
                        c = c + np.asarray(Mstack[nn] @ u2[nn]).reshape(-1)
                    out[nn] = _fwd(nn, D_slabs[nn], c)
                    y_prev = out[nn]
                return out.reshape(-1)

            def linearized_state_solver_st(y, u, rhs):
                """Block forward substitution on the stacked jac_state."""
                y2, u2 = _views(y, u)
                r2 = np.asarray(rhs, dtype=np.float64).reshape(n_t, n)
                x = np.empty((n_t, n), dtype=np.float64)
                for nn in range(n_t):
                    b = r2[nn].copy()
                    if nn > 0:      # sub-block (nn,nn-1) = -M1/tau + e_y
                        b = b + M1_over_tau @ x[nn - 1]
                        if e_jacy[nn] is not None:
                            b = b - np.asarray(
                                e_jacy[nn](y2[nn - 1], u2[nn]) @ x[nn - 1]
                            ).reshape(-1)
                    x[nn] = _fwd(nn, D_slabs[nn], b)
                return x.reshape(-1)

            def adjoint_solver_st(y, u, rhs):
                """Block back substitution on the stacked jac_state^T."""
                y2, u2 = _views(y, u)
                r2 = np.asarray(rhs, dtype=np.float64).reshape(n_t, n)
                p = np.empty((n_t, n), dtype=np.float64)
                for nn in range(n_t - 1, -1, -1):
                    b = r2[nn].copy()
                    if nn < n_t - 1:    # super-block (nn,nn+1) = (-M1/tau+e_y)^T
                        b = b + M1_over_tau_T @ p[nn + 1]
                        if e_jacy[nn + 1] is not None:
                            b = b - np.asarray(
                                sp.csr_matrix(
                                    e_jacy[nn + 1](y2[nn], u2[nn + 1])).T
                                @ p[nn + 1]).reshape(-1)
                    p[nn] = _adj(nn, D_slabs[nn], b)
                return p.reshape(-1)

            state_solver = state_solver_st
            lin_solver = linearized_state_solver_st
            adj_solver = adjoint_solver_st

        # ---- preconditioner wiring (install_as precond/both) ---------------
        # One setup per diagonal block of every matrix set, even when
        # D = M1/tau + K is constant: a matched-Schur factor set here has
        # diagonal blocks that vary per slab and per step (|A| scaling,
        # active-set shift).
        if backend is not None and install_as in ("precond", "both"):
            precond_obj, adjoint_precond_obj = _precond_sweeps(
                backend, adjoint_backend, n_t, n, adjoint_precond)

        pde = PDENonlinear(
            num_state_dof=num_state_dof,
            residual=residual_nl_st,
            jac_state=jac_state_nl_st,
            jac_control=jac_control_nl_st,
            control_block_sizes=[n_t * m_k for m_k in m_sizes],
            state_lump_diag=state_lump_st,
            control_lump_diags=lumps_st,
            control_mass_mat=grams_st,
            hess_state_state=hess_yy_st,
            hess_state_control=hess_yu_st,
            hess_control_control=hess_uu_st,
            hess_state_state_lump=hess_yy_lump_st,
            hess_state_control_lump=None,   # H_yu off-diagonal: no aligned lump
            hess_control_control_lump=hess_uu_lump_st,
            state_solver=state_solver,
            linearized_state_solver=lin_solver,
            adjoint_solver=adj_solver,
            linearized_state_precond=precond_obj,
            adjoint_precond=adjoint_precond_obj,
            default_solver=default_solver,
            lhs_mat=K_st,
            control_ops=control_ops_st,
            rhs_vec=rhs_full,
        )
        return pde, layout

    # ------------------------------------------------------------------
    # Lowering
    # ------------------------------------------------------------------
    def discretize(
        self,
        scheme: TimeDiscretization,
        *,
        spatial_precond=None,
        spatial_default_solver: Optional[str] = None,
        install_as: str = "solver",
        adjoint_precond: bool = True,
        default_solver: str = "iterative",
    ) -> tuple[PDENonlinear, SpaceTimeLayout]:
        """Lower to a stacked :class:`PDENonlinear` + layout.

        Parameters
        ----------
        scheme : the time discretization.  Either :class:`BackwardEuler`
            (fully implicit one-leg: the nonlinearity is sampled at the slab
            endpoints ``t_n``; the stacked Jacobian keeps ``e_y``
            block-diagonal), or :class:`SemiImplicitEuler` (IMEX: the affine
            ``K``/``M_k`` implicit at ``t_n``, the nonlinear remainder ``e``
            explicit at ``(y_{n-1}, u_n)`` so each forward step is a single
            linear solve with the constant ``M1/tau + K``; requires the slab
            PDE to expose the linear split via ``lhs_mat``/``control_ops``).
            Any other scheme raises ``NotImplementedError``.
        spatial_precond : a *spatial* preconditioner (GMG / AMG); when given,
            the block-bidiagonal machinery is auto-wired per ``install_as``.
        spatial_default_solver : ``"direct"`` or ``"cholmod"`` to solve each
            diagonal block with a *direct* factorization instead of a
            multigrid V-cycle.  Mutually exclusive with ``spatial_precond``.
        install_as : ``"solver"`` -> exact time-marching closures
            (``state_solver`` = slab-by-slab damped Newton,
            ``linearized_state_solver`` / ``adjoint_solver`` = block
            forward/back substitution).  The ``max_iter`` forwarded by
            ``state_solve`` caps the Newton iterations *per slab* here (up
            to ``n_t * max_iter`` in total);
            ``"precond"`` -> forward/transpose block-bidiagonal V-cycle
            preconditioners (``linearized_state_precond`` /
            ``adjoint_precond``); ``"both"`` -> both.  The solver-role
            closures are exact (direct factors, or GMRES to rtol 1e-12
            preconditioned by one V-cycle); a single V-cycle is available
            only as a preconditioner, never as a solver.
        adjoint_precond : when False, only the *forward* block-bidiagonal
            preconditioner is wired (``pde.adjoint_precond`` stays None).
        default_solver : passed through to the stacked
            ``PDENonlinear`` (fallback for inner solves when no
            closure / preconditioner applies).
        """
        if install_as not in ("solver", "precond", "both"):
            raise ValueError(
                f"install_as must be 'solver', 'precond', or 'both'; "
                f"got {install_as!r}."
            )
        if not isinstance(scheme, BackwardEuler):
            # SemiImplicitEuler is a BackwardEuler subclass, so it passes here
            # and is dispatched below; only genuinely other schemes are rejected.
            raise NotImplementedError(
                f"TDPDENonlinear supports the BackwardEuler and "
                f"SemiImplicitEuler schemes; got {type(scheme).__name__}."
            )
        if spatial_default_solver is not None and spatial_precond is not None:
            raise ValueError(
                "pass either spatial_precond (a multigrid V-cycle) or "
                "spatial_default_solver (a direct factor), not both."
            )

        slabs, homogeneous = self._resolve_slabs(scheme)
        common = self._common_lowering_data(scheme, slabs, homogeneous)

        if isinstance(scheme, SemiImplicitEuler):
            return self._discretize_semi_implicit(
                scheme, common, slabs, homogeneous,
                spatial_precond=spatial_precond,
                spatial_default_solver=spatial_default_solver,
                install_as=install_as, adjoint_precond=adjoint_precond,
                default_solver=default_solver,
            )

        # ---- fully-implicit backward Euler ---------------------------------
        m_sizes = common.m_sizes
        n_blocks = common.n_blocks
        m_slab = common.m_slab
        n_t = common.n_t
        tau = common.tau
        n = common.n
        num_state_dof = common.num_state_dof
        time_grid = common.time_grid
        cp = common.cp
        grams_st = common.grams_st
        lumps_st = common.lumps_st
        state_lump_st = common.state_lump_st
        layout = common.layout

        # --- stacked time-coupling operator + rhs (zero lhs_mat_0: the whole
        # spatial operator lives in the slab residuals) ---------------------
        ops = SpatialOperators(
            lhs_mat_1=self.lhs_mat_1,
            lhs_mat_0=sp.csr_matrix((n, n)),
            n_space=n,
        )
        T_st = scheme.assemble_state_operator(ops)   # blkdiag(M1/tau)+subdiag(-M1/tau)
        M1_over_tau = (sp.csr_matrix(self.lhs_mat_1) / tau).tocsr()
        M1_over_tau_T = M1_over_tau.T.tocsr()
        rhs_full = scheme.assemble_rhs(
            source_stacked=_stack_source(self.rhs_vec, scheme, n),
            initial_vec=self.initial,
            lhs_mat_1=self.lhs_mat_1,
            n_space=n,
        )
        rhs2 = rhs_full.reshape(n_t, n)

        # --- stacked residual / Jacobian / Hessian closures -----------------
        def _control_view(u):
            u_vec = np.asarray(u, dtype=np.float64).reshape(-1)
            if u_vec.shape[0] != cp.n_ctrl:
                raise ValueError(
                    f"control length {u_vec.shape[0]} must equal "
                    f"num_control_dof {cp.n_ctrl}."
                )
            return cp.gather(u_vec).reshape(n_t, m_slab)

        def _views(y, u):
            y2 = np.asarray(y, dtype=np.float64).reshape(n_t, n)
            return y2, _control_view(u)

        def residual_st(y, u):
            y2, u2 = _views(y, u)
            e = np.empty((n_t, n), dtype=np.float64)
            for nn in range(n_t):
                e[nn] = slabs[nn].residual(y2[nn], u2[nn])
            return (np.asarray(T_st @ np.asarray(y).reshape(-1)).reshape(-1)
                    + e.reshape(-1) - rhs_full)

        def jac_state_st(y, u):
            y2, u2 = _views(y, u)
            B = sp.block_diag(
                [slabs[nn].jac_state(y2[nn], u2[nn]) for nn in range(n_t)],
                format="csr",
            )
            return (T_st + B).tocsr()

        def jac_control_st(y, u):
            y2, u2 = _views(y, u)
            per_slab = [slabs[nn].jac_control(y2[nn], u2[nn])
                        for nn in range(n_t)]
            return [
                sp.block_diag([per_slab[nn][k] for nn in range(n_t)],
                              format="csr").tocsr()
                for k in range(n_blocks)
            ]

        # --- partial-linear split propagation --------------------------------
        # Time-stacking preserves the structure  K Y - M U + e(Y, U) = F:
        # when any slab declares affine pieces, the stacked constants are
        # assembled once here (K_st = time coupling + blkdiag of the declared
        # slab K's; M_st,k = blkdiag of the declared slab M_k's, zero blocks
        # for slabs that keep the piece in their remainder) and only the
        # nonlinear remainder closures are passed to the stacked PDE.  With no
        # declared slab split the fully collapsed closures above are used.
        emit_split = any(s.has_linear_part for s in slabs)
        lhs_mat_st = control_ops_st = rhs_vec_st = None
        residual_nl_st = jac_state_nl_st = jac_control_nl_st = None
        if emit_split:
            zero_nn = sp.csr_matrix((n, n))
            lhs_mat_st = (T_st + sp.block_diag(
                [(s.linear_state_op if s.linear_state_op is not None
                  else zero_nn) for s in slabs],
                format="csr")).tocsr()
            if any(s.linear_control_ops is not None for s in slabs):
                control_ops_st = [
                    sp.block_diag(
                        [(s.linear_control_ops[k]
                          if s.linear_control_ops is not None
                          else sp.csr_matrix((n, m_sizes[k])))
                         for s in slabs],
                        format="csr").tocsr()
                    for k in range(n_blocks)
                ]
            rhs_vec_st = rhs_full.copy()
            for nn in range(n_t):
                if slabs[nn].rhs_vec is not None:
                    rhs_vec_st[nn * n:(nn + 1) * n] += slabs[nn].rhs_vec

            def residual_nl_st(y, u):
                y2, u2 = _views(y, u)
                e = np.empty((n_t, n), dtype=np.float64)
                for nn in range(n_t):
                    e[nn] = slabs[nn].nonlinear_residual_fn(y2[nn], u2[nn])
                return e.reshape(-1)

            if any(s.nonlinear_jac_state_fn is not None for s in slabs):
                def jac_state_nl_st(y, u):
                    y2, u2 = _views(y, u)
                    return sp.block_diag(
                        [(s.nonlinear_jac_state_fn(y2[nn], u2[nn])
                          if s.nonlinear_jac_state_fn is not None
                          else zero_nn)
                         for nn, s in enumerate(slabs)],
                        format="csr").tocsr()
            # else: the stacked state Jacobian is exactly lhs_mat_st
            # (jac_state=None is backed by lhs_mat in the stacked PDE).

            if any(s.nonlinear_jac_control_fn is not None for s in slabs):
                def jac_control_nl_st(y, u):
                    y2, u2 = _views(y, u)
                    per_slab = [
                        (list(s.nonlinear_jac_control_fn(y2[nn], u2[nn]))
                         if s.nonlinear_jac_control_fn is not None
                         else [None] * n_blocks)
                        for nn, s in enumerate(slabs)
                    ]
                    return [
                        sp.block_diag(
                            [(per_slab[nn][k] if per_slab[nn][k] is not None
                              else sp.csr_matrix((n, m_sizes[k])))
                             for nn in range(n_t)],
                            format="csr").tocsr()
                        for k in range(n_blocks)
                    ]
            # else: jac_control=None (backed by control_ops -- a slab without
            # linear_control_ops necessarily has a nonlinear control Jacobian,
            # so control_ops_st is guaranteed non-None here).

        # Hessian blocks: synthesized iff any slab defines the callable
        # (None => the stacked PDE is affine in that pair, zero block).
        # Slabs without the callable contribute explicit zero blocks.
        hess_yy_st = hess_yu_st = hess_uu_st = None
        if any(s.hess_state_state_fn is not None for s in slabs):
            def hess_yy_st(y, u, p):
                y2, u2 = _views(y, u)
                p2 = np.asarray(p, dtype=np.float64).reshape(n_t, n)
                blocks = [
                    (s.hess_state_state_fn(y2[nn], u2[nn], p2[nn])
                     if s.hess_state_state_fn is not None
                     else sp.csr_matrix((n, n)))
                    for nn, s in enumerate(slabs)
                ]
                return sp.block_diag(blocks, format="csr").tocsr()

        if any(s.hess_state_control_fn is not None for s in slabs):
            def hess_yu_st(y, u, p):
                y2, u2 = _views(y, u)
                p2 = np.asarray(p, dtype=np.float64).reshape(n_t, n)
                blocks = [
                    (s.hess_state_control_fn(y2[nn], u2[nn], p2[nn])
                     if s.hess_state_control_fn is not None
                     else sp.csr_matrix((n, m_slab)))
                    for nn, s in enumerate(slabs)
                ]
                stacked = sp.block_diag(blocks, format="csr")
                if cp.perm_mat is None:
                    return stacked.tocsr()
                return (stacked @ cp.perm_mat).tocsr()

        if any(s.hess_control_control_fn is not None for s in slabs):
            def hess_uu_st(y, u, p):
                y2, u2 = _views(y, u)
                p2 = np.asarray(p, dtype=np.float64).reshape(n_t, n)
                blocks = [
                    (s.hess_control_control_fn(y2[nn], u2[nn], p2[nn])
                     if s.hess_control_control_fn is not None
                     else sp.csr_matrix((m_slab, m_slab)))
                    for nn, s in enumerate(slabs)
                ]
                stacked = sp.block_diag(blocks, format="csr")
                if cp.perm_mat is None:
                    return stacked.tocsr()
                return (cp.perm_mat.T @ stacked @ cp.perm_mat).tocsr()

        # Hessian lumps: provided iff *every* slab provides the lump callback;
        # precond-only data.
        hess_yy_lump_st = hess_yu_lump_st = hess_uu_lump_st = None
        if all(s.hess_state_state_lump_fn is not None for s in slabs):
            def hess_yy_lump_st(y, u, p):
                y2, u2 = _views(y, u)
                p2 = np.asarray(p, dtype=np.float64).reshape(n_t, n)
                out = np.empty((n_t, n), dtype=np.float64)
                for nn in range(n_t):
                    out[nn] = slabs[nn].hess_state_state_lump_fn(
                        y2[nn], u2[nn], p2[nn])
                return out.reshape(-1)

        if all(s.hess_control_control_lump_fn is not None for s in slabs):
            def hess_uu_lump_st(y, u, p):
                y2, u2 = _views(y, u)
                p2 = np.asarray(p, dtype=np.float64).reshape(n_t, n)
                out = np.empty((n_t, m_slab), dtype=np.float64)
                for nn in range(n_t):
                    out[nn] = slabs[nn].hess_control_control_lump_fn(
                        y2[nn], u2[nn], p2[nn])
                return cp.scatter(out.reshape(-1))

        # The yu lump is the diagonal of an (N_y, N_u) block: only meaningful
        # for an aligned single-block distributed control (base-class contract).
        if (n_blocks == 1 and m_sizes[0] == n
                and all(s.hess_state_control_lump_fn is not None for s in slabs)):
            def hess_yu_lump_st(y, u, p):
                y2, u2 = _views(y, u)
                p2 = np.asarray(p, dtype=np.float64).reshape(n_t, n)
                out = np.empty((n_t, n), dtype=np.float64)
                for nn in range(n_t):
                    out[nn] = slabs[nn].hess_state_control_lump_fn(
                        y2[nn], u2[nn], p2[nn])
                return out.reshape(-1)

        # --- exact time-marching solver closures (install_as solver/both) ---
        # Hard accuracy contract: direct factors, or GMRES to rtol 1e-12
        # preconditioned by one spatial V-cycle -- never a bare V-cycle.
        state_solver = lin_solver = adj_solver = None
        precond_obj = adjoint_precond_obj = None
        (_fwd_block_solve, _adj_block_solve,
         backend, adjoint_backend) = self._make_block_solvers(
             spatial_precond, spatial_default_solver, time_grid)

        def _slab_context(nn: int, role: str) -> str:
            return (f"TDPDENonlinear {role} at slab {nn} "
                    f"(t={time_grid[nn]:g})")

        if _fwd_block_solve is not None and install_as in ("solver", "both"):

            def _slab_diag(nn, y_n, u_n):
                return (M1_over_tau + slabs[nn].jac_state(y_n, u_n)).tocsr()

            def state_solver_st(u, y0=None, tol=None, max_iter=None):
                """Time-marching damped Newton (exact nonlinear block
                forward substitution of the stacked backward-Euler system).

                ``max_iter`` is a *per-slab* Newton cap (up to
                ``n_t * max_iter`` iterations in total).
                """
                u2 = _control_view(u)
                tol_total = 1e-10 if tol is None else float(tol)
                tol_slab = tol_total / np.sqrt(n_t)
                it_max = 50 if max_iter is None else int(max_iter)
                y0_2 = None if y0 is None else np.asarray(
                    y0, dtype=np.float64).reshape(n_t, n)
                out = np.empty((n_t, n), dtype=np.float64)
                y_prev = (self.initial.copy() if self.initial is not None
                          else np.zeros(n))
                for nn in range(n_t):
                    # Slab 0: rhs2[0] already contains (M1/tau) y0 (the fold).
                    c = rhs2[nn] + (M1_over_tau @ y_prev if nn > 0 else 0.0)
                    v = (y0_2[nn].copy() if y0_2 is not None
                         else y_prev.copy())
                    slab = slabs[nn]
                    u_n = u2[nn]
                    r = M1_over_tau @ v + slab.residual(v, u_n) - c
                    r_norm = float(np.linalg.norm(r))
                    for _ in range(it_max):
                        if r_norm <= tol_slab:
                            break
                        D = _slab_diag(nn, v, u_n)
                        delta = _fwd_block_solve(nn, D, -r)
                        t = 1.0
                        while t > 1e-6:
                            r_t = (M1_over_tau @ (v + t * delta)
                                   + slab.residual(v + t * delta, u_n) - c)
                            if float(np.linalg.norm(r_t)) < (1.0 - 1e-4 * t) * r_norm:
                                break
                            t *= 0.5
                        v = v + t * delta
                        r = M1_over_tau @ v + slab.residual(v, u_n) - c
                        r_norm = float(np.linalg.norm(r))
                    if not (r_norm <= tol_slab):   # 'not <=' also catches NaN
                        warnings.warn(
                            f"{_slab_context(nn, 'marching Newton')} did not "
                            f"reach tol={tol_slab:.1e} within {it_max} "
                            f"iterations (final ||r||_2 = {r_norm:.3e}); the "
                            f"returned state is inexact.",
                            RuntimeWarning, stacklevel=2)
                    out[nn] = v
                    y_prev = v
                return out.reshape(-1)

            def linearized_state_solver_st(y, u, rhs):
                """Block forward substitution on the stacked e_y."""
                y2, u2 = _views(y, u)
                r2 = np.asarray(rhs, dtype=np.float64).reshape(n_t, n)
                x = np.empty((n_t, n), dtype=np.float64)
                for nn in range(n_t):
                    b = r2[nn] + (M1_over_tau @ x[nn - 1] if nn > 0 else 0.0)
                    x[nn] = _fwd_block_solve(
                        nn, _slab_diag(nn, y2[nn], u2[nn]), b)
                return x.reshape(-1)

            def adjoint_solver_st(y, u, rhs):
                """Block back substitution on the stacked e_y^T (factors
                D_n^T, exact also for non-symmetric spatial Jacobians)."""
                y2, u2 = _views(y, u)
                r2 = np.asarray(rhs, dtype=np.float64).reshape(n_t, n)
                p = np.empty((n_t, n), dtype=np.float64)
                for nn in range(n_t - 1, -1, -1):
                    b = r2[nn] + (M1_over_tau_T @ p[nn + 1]
                                  if nn < n_t - 1 else 0.0)
                    p[nn] = _adj_block_solve(
                        nn, _slab_diag(nn, y2[nn], u2[nn]), b)
                return p.reshape(-1)

            state_solver = state_solver_st
            lin_solver = linearized_state_solver_st
            adj_solver = adjoint_solver_st

        # --- preconditioner wiring (install_as precond/both) ----------------
        # One setup per diagonal block of every matrix set: the e_y diagonal
        # blocks vary per slab and per step.
        if backend is not None and install_as in ("precond", "both"):
            precond_obj, adjoint_precond_obj = _precond_sweeps(
                backend, adjoint_backend, n_t, n, adjoint_precond)

        pde = PDENonlinear(
            num_state_dof=num_state_dof,
            residual=residual_nl_st if emit_split else residual_st,
            jac_state=jac_state_nl_st if emit_split else jac_state_st,
            jac_control=jac_control_nl_st if emit_split else jac_control_st,
            control_block_sizes=[n_t * m_k for m_k in m_sizes],
            state_lump_diag=state_lump_st,
            control_lump_diags=lumps_st,
            control_mass_mat=grams_st,
            hess_state_state=hess_yy_st,
            hess_state_control=hess_yu_st,
            hess_control_control=hess_uu_st,
            hess_state_state_lump=hess_yy_lump_st,
            hess_state_control_lump=hess_yu_lump_st,
            hess_control_control_lump=hess_uu_lump_st,
            state_solver=state_solver,
            linearized_state_solver=lin_solver,
            adjoint_solver=adj_solver,
            linearized_state_precond=precond_obj,
            adjoint_precond=adjoint_precond_obj,
            default_solver=default_solver,
            lhs_mat=lhs_mat_st,
            control_ops=control_ops_st,
            rhs_vec=rhs_vec_st,
        )
        return pde, layout
