from abc import ABC, abstractmethod
from collections.abc import Sequence

import scipy as scp
import numpy as np

from ...fem.mesh.base import Mesh
from ...fem.space.base import FESpace
from ...preconditioners.base import Preconditioner
from ...utils.fast_csr import as_kernel_csr


class GeometricMultigrid(Preconditioner):
    """Abstract base class for geometric multigrid solvers.

    Subclasses are responsible for constructing the finite element space
    hierarchy from the supplied mesh hierarchy (typically in ``__init__``)
    and for implementing the prolongation operator between two adjacent
    meshes via :meth:`_construct_res_step`.  ``num_solve_calls`` counts the
    :meth:`solve` calls (each ``n_cycles`` V-cycles) and is never reset.

    Parameters
    ----------
    n_cycles : int
        Number of V-cycles per :meth:`solve` call, composed as the
        stationary iteration ``z <- z + V(r - A z)`` on the fine matrix
        (``A_free_list[0]``, so the composition is per-state correct when
        callers thread cached ``set_matrix`` states, e.g. the per-slab
        blocks of ``BlkBidiagSweep``).  For symmetric matrices and
        smoothers the composition stays a linear symmetric operator, hence
        a valid MINRES preconditioner block.
    """

    mesh_hierarchy: Sequence["Mesh"]
    fe_space_hierarchy: Sequence["FESpace"]
    num_mesh: int
    # Class-level defaults for subclasses that bypass ``__init__`` (e.g.
    # ``PrebuiltMultigrid``).
    n_cycles: int = 1
    num_solve_calls: int = 0

    def __init__(
        self,
        mesh_hierarchy: Sequence["Mesh"],
        fe_space_hierarchy: Sequence["FESpace"],
        n_cycles: int = 1,
    ):
        assert len(mesh_hierarchy) == len(fe_space_hierarchy)
        if int(n_cycles) < 1:
            raise ValueError("n_cycles must be a positive integer.")
        self.mesh_hierarchy = mesh_hierarchy
        self.fe_space_hierarchy = fe_space_hierarchy
        self.num_mesh = len(mesh_hierarchy)
        self.n_cycles = int(n_cycles)
        self.res_free_list = []
        self.res_free_tr_list = []

    @abstractmethod
    def _construct_res_step(self, old_mesh: "Mesh", new_mesh: "Mesh"):
        """Build the prolongation operator from ``old_mesh`` to ``new_mesh``."""
        raise NotImplementedError

    def construct_res_list(self):
        self.res_free_list = []
        for i in range(self.num_mesh - 1):
            R = self._construct_res_step(self.mesh_hierarchy[i], self.mesh_hierarchy[i + 1])
            free_dof_prev = self.fe_space_hierarchy[i].get_freeDof()
            free_dof_now = self.fe_space_hierarchy[i + 1].get_freeDof()
            self.res_free_list.append(R[free_dof_now, :][:, free_dof_prev])
        self.num_grid = len(self.res_free_list)
        fine_first = []
        mu0 = 2
        smoothingRatio = 2
        self.mui = [mu0]
        for i in range(self.num_grid):
            current_matrix =self.res_free_list[self.num_grid-1-i]
            fine_first.append(current_matrix)
            self.mui.append(self.mui[i] * smoothingRatio)
            if current_matrix.shape[1]<100:
                break
        self.res_free_list = fine_first
        # Prolongations are mesh-level data, independent of the matrix handed
        # to set_matrix, so their transposes stay valid across set_matrix calls.
        self.res_free_tr_list = [
            scp.sparse.csr_array(R.T) for R in self.res_free_list
        ]
        self.level = len(self.res_free_list)
        self._compile_transfer_matvecs()

    def _compile_transfer_matvecs(self):
        """Pre-wrap transfer operators for direct-kernel mat-vecs in solve."""
        self._res_matvec_list = [as_kernel_csr(R) for R in self.res_free_list]
        self._res_tr_matvec_list = [
            as_kernel_csr(R) for R in self.res_free_tr_list
        ]

    # ------------------------------------------------------------------
    # Smoother hooks (default: damped Jacobi with weight 1/2)
    # ------------------------------------------------------------------
    def _smoother_setup(self, matrix):
        """Per-level smoother payload cached in ``Smoother_list``.

        Called by :meth:`set_matrix` for every level matrix.  The default
        damped-Jacobi payload is the column ``2 diag(A_l)``; :meth:`solve`
        never interprets it, only the matching ``_presmooth`` /
        ``_postsmooth`` hooks do.
        """
        return 2.0 * matrix.diagonal().reshape(-1, 1)

    def _presmooth(self, j, r):
        """Pre-smoothing at level ``j`` from a zero initial guess.

        ``mui[j]`` damped-Jacobi sweeps (the count doubles per coarser
        level: variable V-cycle).  ``r`` is a column residual; returns the
        smoothed correction column.
        """
        e = r / self.Smoother_list[j]
        for _ in range(self.mui[j] - 1):
            e += (r - self.A_free_list[j] @ e) / self.Smoother_list[j]
        return e

    def _postsmooth(self, j, e, r):
        """Post-smoothing at level ``j`` starting from the corrected ``e``.

        Same sweep count as :meth:`_presmooth`, so the V-cycle is a
        symmetric operator for symmetric level matrices.
        """
        for _ in range(self.mui[j]):
            e += (r - self.A_free_list[j] @ e) / self.Smoother_list[j]
        return e

    def set_matrix(self, matrix):
        # Normalize a ``scipy.sparse`` matrix to ``csr_array`` for the V-cycle
        # arithmetic below.
        if isinstance(matrix, scp.sparse.spmatrix):
            matrix = scp.sparse.csr_array(matrix)
        A_free_list = [matrix]
        Smoother_list = [self._smoother_setup(matrix)]

        for R_now, R_tr in zip(self.res_free_list, self.res_free_tr_list):
            matrix = R_tr @ (matrix @ R_now)
            Smoother_now = self._smoother_setup(matrix)
            A_free_list.append(matrix)
            Smoother_list.append(Smoother_now)

        invA_c = scp.linalg.inv(matrix.todense())
        # Wrap for direct-kernel mat-vecs in solve; the V-cycle only ever
        # multiplies these by dense vectors.
        A_free_list = [as_kernel_csr(A) for A in A_free_list]
        self.A_free_list = A_free_list
        self.Smoother_list = Smoother_list
        self.invA_c = invA_c
        return A_free_list, Smoother_list, invA_c

    def solve(self, r, A_free_list=None, Smoother_list=None, invA_c=None):
        if A_free_list is not None:
            self.A_free_list = A_free_list
        if Smoother_list is not None:
            self.Smoother_list = Smoother_list
        if invA_c is not None:
            self.invA_c = invA_c
        assert hasattr(self, 'A_free_list') and hasattr(self, 'Smoother_list') and hasattr(self, 'invA_c'), "set_V must be called before V_fun"
        self.num_solve_calls = self.num_solve_calls + 1
        z = self._v_cycle(r)
        # Stationary composition on the current fine matrix.
        for _ in range(self.n_cycles - 1):
            z = z + self._v_cycle(r - self.A_free_list[0] @ z)
        return z

    def _v_cycle(self, r):
        """One V-cycle on the state set by :meth:`solve` / :meth:`set_matrix`."""
        ri = [r]
        ei = []
        for j in range(self.level):
            ei.append(self._presmooth(j, ri[j]))
            ri.append(self._res_tr_matvec_list[j] @ (ri[j] - self.A_free_list[j] @ ei[j]))
        ei.append(self.invA_c @ ri[-1])
        for k in range(self.level):
            i = self.level - k - 1
            ei[i] += self._res_matvec_list[i] @ ei[i + 1]
            ei[i] = self._postsmooth(i, ei[i], ri[i])
        return ei[0]

    # ------------------------------------------------------------------
    # High-level solver factories
    # ------------------------------------------------------------------
    def make_solver(self, A):
        """Return a callable ``solver(b)`` that applies :meth:`solve` to ``A x = b``.

        The MG setup for ``A`` is built once by :meth:`set_matrix` and captured
        in the closure.  ``b`` may be a 1-D or column array; the result is 1-D.
        """
        import numpy as _np

        A_list, S_list, invA_c = self.set_matrix(A)

        def solver(b):
            r = _np.asarray(b).reshape(-1, 1)
            return _np.asarray(
                self.solve(r, A_list, S_list, invA_c)
            ).reshape(-1)

        return solver

    def make_cached_generalized_solver(self):
        """Return a closure ``solver(L, b)`` that lazily caches MG setups per ``L``.

        The cache holds a strong reference to the most recently seen ``L``
        and compares by identity (an ``id()``-keyed cache would let a freed
        matrix's id be reused, silently keeping a stale hierarchy).
        """

        cache: dict = {}

        def solver(L, b):
            if cache.get("mat") is not L:
                cache.clear()
                cache["mat"] = L
                cache["setup"] = self.set_matrix(L)
            A_list, S_list, invA_c = cache["setup"]
            r = np.asarray(b).reshape(-1, 1)
            return np.asarray(
                self.solve(r, A_list, S_list, invA_c)
            ).reshape(-1)

        return solver
