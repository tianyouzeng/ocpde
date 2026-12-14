"""User-facing semi-discrete parabolic PDE + lowering to ``PDELinear``.

``TDPDELinear`` takes spatial matrices assembled with any FEM library.  The
semi-discrete system is

    lhs_mat_1 y'(t) + lhs_mat_0 y(t) = sum_i control_ops[i] u_i(t) + rhs_vec(t),
    y(0) = initial,

i.e. ``lhs_mat_1`` multiplies ``y'`` and ``lhs_mat_0`` multiplies ``y`` (neither
is assumed to be a mass / stiffness matrix -- both are used verbatim), each
``control_ops[i]`` (``B_i``) couples one control block, and ``rhs_vec`` is the
(possibly time-dependent) discrete source.

:meth:`discretize` lowers it -- via a :class:`TimeDiscretization` scheme -- to a
plain :class:`PDELinear` (stacked space-time matrices) plus a
:class:`SpaceTimeLayout`.  The returned PDE is an ordinary
``PDELinear`` so every solver consumes it unchanged
(composition, not inheritance).  ``discretize`` also auto-wires the
block-bidiagonal time sweeps from a single *spatial* preconditioner.
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from collections.abc import Callable

from ..preconditioners.krylov import KrylovSpatialSolver
from ..problems.pde.linear import PDELinear
from ..utils.typing import SparseMatrix
from .bidiag import BlkBidiagSweep, _precond_sweeps, _spatial_backends
from .layout import SpaceTimeLayout
from .schemes import TimeDiscretization, SpatialOperators, ControlCoupling


# A time-dependent source: a callable ``t -> (n_space,)`` discrete load, a
# pre-stacked array (``(n_t, n_space)`` or flat ``n_t*n_space``), or ``None``.
SourceSpec = Union[Callable[[float], npt.NDArray], npt.NDArray, None]


def _rowsum(matrix: SparseMatrix) -> npt.NDArray:
    return np.asarray(sp.csr_matrix(matrix).sum(axis=1), dtype=np.float64).reshape(-1)


def _stack_source(
    source: SourceSpec, scheme: TimeDiscretization, n_space: int
) -> npt.NDArray:
    """Stack a (possibly time-dependent) source into a length ``n_t*n_space`` vector."""
    n_t = scheme.n_t
    total = n_t * n_space
    if source is None:
        return np.zeros(total, dtype=np.float64)
    if callable(source):
        out = np.zeros(total, dtype=np.float64)
        for n, t_n in enumerate(scheme.time_grid):
            out[n * n_space:(n + 1) * n_space] = np.asarray(
                source(float(t_n)), dtype=np.float64
            ).reshape(-1)
        return out
    arr = np.asarray(source, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape != (n_t, n_space):
            raise ValueError(
                f"2-D source shape {arr.shape} != (n_t, n_space) "
                f"({n_t}, {n_space})."
            )
        return arr.reshape(-1).copy()
    arr = arr.reshape(-1)
    if arr.shape[0] != total:
        raise ValueError(
            f"stacked source length {arr.shape[0]} != n_t*n_space {total}."
        )
    return arr.copy()


class TDPDELinear:
    """Semi-discrete first-order-in-time linear PDE (spatial operators only).

    Parameters
    ----------
    lhs_mat_1 : the spatial operator multiplying ``y'`` (n_space x n_space, on
        free DOFs).  *Not* assumed to be a mass matrix -- it is used verbatim in
        the lowering, so to use a mass-lumped time derivative pass the lumped
        diagonal matrix here (``scipy.sparse.diags(mass_lump_diag)``).
    lhs_mat_0 : the spatial operator multiplying ``y`` (n_space x n_space).
    control_ops : sequence ``[B_1, ..., B_K]`` of per-slab control couplings
        (``B_i`` has shape ``n_space x m_i``).  For a distributed control this
        is the (lumped or consistent) state mass; for a scalar boundary control
        it is a single column.
    control_grams : optional sequence ``[R_1, ..., R_K]`` of per-slab
        control-space Gram matrices (``R_i`` is ``m_i x m_i``), the
        multiplier coupling.  Defaults to ``control_ops[i]`` (requires it to be
        square, the distributed case).
    control_gram_lumps : optional per-block lumped diagonals of ``R_i``;
        default is the row-sum of each gram.
    control_time_weights : optional per-block stacking weights ``w_i`` so the
        stacked gram is ``kron(diag(w_i), R_i)``.  ``None`` per block means
        ``ones`` ("drop tau"); pass ``scheme.time_quadrature_weights()`` for a
        true L^2(0,T) scaling (e.g. scalar boundary control).
    state_mass_lump : lumped diagonal of the *state L^2-mass* (length n_space),
        tiled across time to form the stacked ``state_lump_diag``.  This is a
        property of the state inner product, *not* of ``lhs_mat_1``; it defaults
        to the row-sum of ``lhs_mat_1`` (exact when ``lhs_mat_1`` is the lumped
        state mass, the standard lumping when it is the consistent mass) but
        should be supplied explicitly otherwise.  The default is rejected with
        a ``ValueError`` if any row-sum is non-positive, i.e. when ``lhs_mat_1``
        does not look like a mass matrix.
    rhs_vec : the discrete source.  Either a callable ``t -> (n_space,)`` load,
        a pre-stacked array (``(n_t, n_space)`` or flat ``n_t*n_space``), or
        ``None`` (no source).
    initial : the free-DOF initial state ``y0`` (length n_space), or ``None``.
    free_coords : optional free-DOF coordinates ``(n_space, gdim)`` attached to
        the layout so :meth:`SpaceTimeLayout.nodal_interpolation` is available
        for targets / exact-solution comparisons.
    """

    def __init__(
        self,
        lhs_mat_1: SparseMatrix,
        lhs_mat_0: SparseMatrix,
        control_ops: Sequence[SparseMatrix],
        *,
        control_grams: Optional[Sequence[SparseMatrix]] = None,
        control_gram_lumps: Optional[Sequence[npt.NDArray]] = None,
        control_time_weights: Optional[Sequence[Optional[npt.NDArray]]] = None,
        state_mass_lump: Optional[npt.NDArray] = None,
        rhs_vec: SourceSpec = None,
        initial: Optional[npt.NDArray] = None,
        free_coords: Optional[npt.NDArray] = None,
    ):
        self.lhs_mat_1 = lhs_mat_1
        self.lhs_mat_0 = lhs_mat_0
        n_space = int(lhs_mat_1.shape[0])
        if lhs_mat_1.shape != (n_space, n_space):
            raise ValueError(f"lhs_mat_1 must be square; got {lhs_mat_1.shape}.")
        if lhs_mat_0.shape != (n_space, n_space):
            raise ValueError(
                f"lhs_mat_0 must match lhs_mat_1 shape ({n_space}, {n_space}); "
                f"got {lhs_mat_0.shape}."
            )

        self.control_ops: tuple[SparseMatrix, ...] = tuple(control_ops)
        if len(self.control_ops) == 0:
            raise ValueError("control_ops must contain at least one block.")
        for k, B_k in enumerate(self.control_ops):
            if B_k.shape[0] != n_space:
                raise ValueError(
                    f"control_ops[{k}] must have {n_space} rows; got {B_k.shape}."
                )

        # Control-space Gram matrices (default to the coupling op when square).
        if control_grams is None:
            grams = []
            for k, B_k in enumerate(self.control_ops):
                if B_k.shape[0] != B_k.shape[1]:
                    raise ValueError(
                        f"control_grams must be supplied explicitly when "
                        f"control_ops[{k}] is non-square (shape {B_k.shape})."
                    )
                grams.append(B_k)
        else:
            grams = list(control_grams)
            if len(grams) != len(self.control_ops):
                raise ValueError(
                    "control_grams must have one entry per control block."
                )
        self.control_grams: tuple[SparseMatrix, ...] = tuple(grams)

        if control_gram_lumps is None:
            self.control_gram_lumps = tuple(_rowsum(R) for R in self.control_grams)
        else:
            lumps = list(control_gram_lumps)
            if len(lumps) != len(self.control_ops):
                raise ValueError(
                    "control_gram_lumps must have one entry per control block."
                )
            self.control_gram_lumps = tuple(
                np.asarray(g, dtype=np.float64).reshape(-1) for g in lumps
            )

        if control_time_weights is None:
            self.control_time_weights: tuple[Optional[npt.NDArray], ...] = tuple(
                None for _ in self.control_ops
            )
        else:
            tw = list(control_time_weights)
            if len(tw) != len(self.control_ops):
                raise ValueError(
                    "control_time_weights must have one entry per control block."
                )
            self.control_time_weights = tuple(tw)

        if state_mass_lump is None:
            lump = _rowsum(lhs_mat_1)
            if np.any(lump <= 0.0):
                raise ValueError(
                    "state_mass_lump defaults to the row-sum of lhs_mat_1, "
                    "which is not all positive; pass state_mass_lump "
                    "explicitly."
                )
            self.state_mass_lump = lump
        else:
            self.state_mass_lump = np.asarray(
                state_mass_lump, dtype=np.float64
            ).reshape(-1)
            if self.state_mass_lump.shape[0] != n_space:
                raise ValueError(
                    f"state_mass_lump length {self.state_mass_lump.shape[0]} "
                    f"!= n_space {n_space}."
                )

        self.rhs_vec = rhs_vec
        self.initial = None if initial is None else np.asarray(
            initial, dtype=np.float64
        ).reshape(-1)
        self.free_coords = None if free_coords is None else np.asarray(free_coords)
        self._n_space = n_space

    @property
    def n_space(self) -> int:
        return self._n_space

    # ------------------------------------------------------------------
    # Spatial-operator bundle
    # ------------------------------------------------------------------
    def spatial_operators(self) -> SpatialOperators:
        return SpatialOperators(
            lhs_mat_1=self.lhs_mat_1,
            lhs_mat_0=self.lhs_mat_0,
            n_space=self._n_space,
        )

    def _couplings(self) -> list[ControlCoupling]:
        couplings: list[ControlCoupling] = []
        for B_k, R_k, lump_k, tw_k in zip(
            self.control_ops,
            self.control_grams,
            self.control_gram_lumps,
            self.control_time_weights,
        ):
            couplings.append(
                ControlCoupling(
                    spatial_op=B_k,
                    gram=R_k,
                    gram_lump_diag=lump_k,
                    m=int(B_k.shape[1]),
                    time_weights=tw_k,
                )
            )
        return couplings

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
    ) -> tuple[PDELinear, SpaceTimeLayout]:
        """Lower to a stacked :class:`PDELinear` + layout.

        Parameters
        ----------
        scheme : the time discretization (e.g. ``BackwardEuler(n_t, t_final)``).
        spatial_precond : a *spatial* preconditioner (GMG / AMG); when given,
            the block-bidiagonal time sweeps are auto-wired.
        spatial_default_solver : ``"direct"`` or ``"cholmod"`` to solve each
            diagonal block with a single reused *direct* factorization instead
            of a multigrid V-cycle.  Builds
            :class:`~ocpde.preconditioners.direct.DirectSpatialSolver` block
            solvers internally, so it is mutually exclusive with
            ``spatial_precond``.
        install_as : ``"solver"`` -> ``state_solver``/``adjoint_solver``, exact
            sweeps whose block solves are the direct factors or CG/GMRES to
            rtol 1e-12 preconditioned by one V-cycle; ``"precond"`` ->
            ``precond``/``adjoint_precond``, sweeps over one V-cycle (or
            factor) per block; ``"both"`` -> both.
        adjoint_precond : when False, only the *forward* block-bidiagonal
            preconditioner is wired (``pde.adjoint_precond`` stays None, so
            solvers reuse the forward sweep for the transpose apply --
            acceptable for nearly-symmetric setups).
        """
        if install_as not in ("solver", "precond", "both"):
            raise ValueError(
                f"install_as must be 'solver', 'precond', or 'both'; "
                f"got {install_as!r}."
            )
        if spatial_default_solver is not None and spatial_precond is not None:
            raise ValueError(
                "pass either spatial_precond (a multigrid V-cycle) or "
                "spatial_default_solver (a reused direct factor), not both."
            )
        backend, adjoint_backend = _spatial_backends(
            spatial_precond, spatial_default_solver)
        ops = self.spatial_operators()
        couplings = self._couplings()

        # --- stacked operators -------------------------------------------
        K_stacked = scheme.assemble_state_operator(ops)
        source_stacked = _stack_source(self.rhs_vec, scheme, self._n_space)
        rhs = scheme.assemble_rhs(
            source_stacked=source_stacked,
            initial_vec=self.initial,
            lhs_mat_1=self.lhs_mat_1,
            n_space=self._n_space,
        )
        control_ops = [scheme.assemble_control_op(c) for c in couplings]
        control_grams = [scheme.assemble_control_gram(c) for c in couplings]
        control_lump_diags = [
            scheme.assemble_control_gram_lump(c) for c in couplings
        ]
        state_lump_diag = np.tile(self.state_mass_lump, scheme.n_t)

        n_t = scheme.n_t
        n_space = self._n_space
        num_state_dof = n_t * n_space

        layout = SpaceTimeLayout(
            n_t=n_t,
            n_space=n_space,
            control_space_sizes=tuple(int(c.m) for c in couplings),
            time_grid=scheme.time_grid,
            tau=scheme.tau,
            free_coords=self.free_coords,
        )

        # --- preconditioner / solver wiring ------------------------------
        precond_obj = adjoint_precond_obj = None
        state_solver = adjoint_solver = None
        if backend is not None and install_as in ("precond", "both"):
            precond_obj, adjoint_precond_obj = _precond_sweeps(
                backend, adjoint_backend, n_t, n_space, adjoint_precond)
        if backend is not None and install_as in ("solver", "both"):
            # Exact, transpose-aware block solves: the adjoint sweep needs
            # D^{-T}, which a solve with D only matches for a symmetric D.
            if spatial_default_solver is None:
                fwd_block = KrylovSpatialSolver(backend)
                adj_block = KrylovSpatialSolver(backend, transpose=True)
            else:
                fwd_block, adj_block = backend, adjoint_backend
            state_sweep = BlkBidiagSweep(
                fwd_block, n_blocks=n_t, block_size=n_space,
                assume_constant_diag=True)
            adjoint_sweep = BlkBidiagSweep(
                adj_block, n_blocks=n_t, block_size=n_space, transpose=True,
                assume_constant_diag=True)
            state_sweep.set_matrix(K_stacked)
            adjoint_sweep.set_matrix(K_stacked)
            state_solver = state_sweep.solve
            adjoint_solver = adjoint_sweep.solve

        pde = PDELinear(
            num_state_dof=num_state_dof,
            lhs_mat=K_stacked,
            control_ops=control_ops,
            rhs_vec=rhs,
            state_lump_diag=state_lump_diag,
            control_lump_diags=control_lump_diags,
            control_mass_mat=control_grams,
            precond=precond_obj,
            adjoint_precond=adjoint_precond_obj,
            state_solver=state_solver,
            adjoint_solver=adjoint_solver,
        )
        return pde, layout
