import numpy as np
import scipy.sparse

from .base import PDEBase
from ...preconditioners.base import Preconditioner
from ...linalg.direct import direct_factor, lu_factor
from ...utils.vector import as_vector

from typing import Optional, Sequence
from collections.abc import Callable
from numpy.typing import NDArray
from ...utils.typing import SparseMatrix


class PDELinear(PDEBase):
    '''
    A discretized parameterized linear PDE of the form
        K y = sum_k M_k u_k + f
    where K is the (square) state operator and each M_k is a (possibly
    rectangular) control-coupling operator that maps the k-th control block
    u_k (length n_{c,k}) into the state DOF space (length n_state).

    Time-independent and time-dependent PDEs can both be formulated this way,
    by stacking variables across time steps into long vectors and building the
    corresponding block matrices.

    Parameters
    ----------
    num_state_dof : int
        Dimension of the discrete state space (= rows of K and each M_k).
    lhs_mat : SparseMatrix
        Square state operator K of shape (num_state_dof, num_state_dof).
    control_ops : sequence[SparseMatrix]
        List of control-coupling operators [M_1, ..., M_K]. Each M_k has shape
        (num_state_dof, n_{c,k}). For a single distributed control with control
        space equal to the state space, this is a single-element list.
    rhs_vec : NDArray
        Right-hand side vector f of length num_state_dof.
    state_lump_diag : NDArray
        Lumped diagonal of the state-side mass matrix, length num_state_dof.
    control_lump_diags : sequence[NDArray]
        List of lumped diagonals of the control-side mass matrices, one per
        block. Used to scale the per-block multiplier coupling.
    control_mass_mat : sequence[SparseMatrix]
        Per-block square Gram / mass matrix R_k of the control space W_k,
        with shape (n_{c,k}, n_{c,k}): the multiplier coupling of the
        control-stationarity row ``J_u(y,u) - sum_k M_k^T p + R_k mu_k = 0``, with
        R_k = <phi^{(W_k)}_i, phi^{(W_k)}_j>_{W_k}.  In general R_k differs
        from both ``lhs_mat`` and ``control_ops[k]`` (different bases or
        domains, non-L^2 inner products).
    adjoint_lhs_mat : SparseMatrix, optional
        Pre-computed K^T. If None, a lazy transpose `lhs_mat.T` is used.
    solver : callable, optional
        User-supplied solver for `K y = f + M u`. Receives the concatenated
        control vector and returns the state.
    precond : Preconditioner, optional
        Preconditioner for K-like systems.
    state_solver : callable, optional
        Optional user-supplied solver for `K y = rhs` (arbitrary RHS, no
        ``f`` added).  Receives a length-`num_state_dof` right-hand side
        and returns the state.  Distinct from ``solver``, which takes a
        *control* vector.
    adjoint_solver : callable, optional
        Optional user-supplied solver for `K^T p = rhs`.  Receives the
        right-hand side (length `num_state_dof`) and returns the adjoint
        variable.
    adjoint_precond : Preconditioner, optional
        Optional preconditioner for K^T-like systems.  Contract: it is
        *configured from the forward matrix* (``set_matrix`` receives ``K``,
        never ``K^T``) and its ``solve`` approximates ``K^{-T}`` -- the
        transposition is owned by the preconditioner instance (e.g.
        ``BlkBidiagSweep(transpose=True)``).  When None, callers
        should fall back to `precond` (acceptable for symmetric K).
    default_solver : {'iterative', 'direct', 'cholmod'}, optional
        Selects the *fallback* used by :meth:`solve` / :meth:`state_solve` /
        :meth:`adjoint_solve` when neither a user solver closure nor a
        preconditioner is set for that operator.  ``'iterative'`` (default)
        uses unpreconditioned GMRES.  ``'direct'`` uses a sparse LU
        factorization (:func:`scipy.sparse.linalg.factorized` -- UMFPACK-backed
        when scikit-umfpack is installed, else SuperLU), factored once and
        cached on the instance.  ``'cholmod'`` caches a single CHOLMOD factor
        (needs ``scikit-sparse``) of ``lhs_mat`` for both the state and adjoint
        solves (``K^T = K``).
        If ``scikit-sparse`` is not installed it warns and degrades to the
        ``'direct'`` LU; a *non-symmetric* ``lhs_mat`` is rejected (CHOLMOD
        reads one triangle).  Both direct modes are for an ``lhs_mat`` small
        enough to factor (e.g. an elliptic spatial operator), not a large
        stacked space-time operator.  (Solver closures and preconditioners,
        when set, always take precedence over this fallback.)
    '''

    def __init__(
        self,
        num_state_dof: int,
        lhs_mat: SparseMatrix,
        control_ops: Sequence[SparseMatrix],
        rhs_vec: NDArray,
        state_lump_diag: NDArray,
        control_lump_diags: Sequence[NDArray],
        control_mass_mat: Sequence[SparseMatrix],
        adjoint_lhs_mat: Optional[SparseMatrix] = None,
        solver: Optional[Callable[[NDArray], NDArray]] = None,
        precond: Optional[Preconditioner] = None,
        state_solver: Optional[Callable[[NDArray], NDArray]] = None,
        adjoint_solver: Optional[Callable[[NDArray], NDArray]] = None,
        adjoint_precond: Optional[Preconditioner] = None,
        default_solver: str = "iterative",
    ):
        self.num_state_dof = int(num_state_dof)
        self.lhs_mat = lhs_mat
        self.rhs_vec = as_vector(rhs_vec)
        self.state_lump_diag = as_vector(state_lump_diag)
        self.solver = solver
        self.precond = precond
        self.state_solver = state_solver
        self.adjoint_solver = adjoint_solver
        self.adjoint_precond = adjoint_precond

        if default_solver not in ("iterative", "direct", "cholmod"):
            raise ValueError(
                f"default_solver must be 'iterative', 'direct' or 'cholmod'; "
                f"got {default_solver!r}."
            )
        self.default_solver = default_solver
        # Lazily built direct factors.  ``'direct'`` factors K and K^T
        # separately (``factorized`` solves only the forward system); under
        # ``'cholmod'`` (K^T = K) ``_factor_adjoint`` aliases ``_factor_forward``.
        self._factor_forward: Optional[Callable[[NDArray], NDArray]] = None
        self._factor_adjoint: Optional[Callable[[NDArray], NDArray]] = None
        # Tri-state for the cholmod path: None = untried, True = CHOLMOD active,
        # False = scikit-sparse absent so fell back to the umfpack/SuperLU LU.
        self._chol_ok: Optional[bool] = None

        if self.lhs_mat.shape != (self.num_state_dof, self.num_state_dof):
            raise ValueError(
                f"lhs_mat must have shape ({self.num_state_dof}, {self.num_state_dof}); "
                f"got {self.lhs_mat.shape}."
            )
        if self.rhs_vec.shape[0] != self.num_state_dof:
            raise ValueError("rhs_vec length must match num_state_dof.")
        if self.state_lump_diag.shape[0] != self.num_state_dof:
            raise ValueError("state_lump_diag length must match num_state_dof.")

        control_ops = list(control_ops)
        control_lump_diags = list(control_lump_diags)
        if len(control_ops) == 0:
            raise ValueError("control_ops must contain at least one block.")
        if len(control_ops) != len(control_lump_diags):
            raise ValueError(
                "control_ops and control_lump_diags must have the same length."
            )

        block_sizes: list[int] = []
        normalized_diags: list[NDArray] = []
        for k, (M_k, lump_k) in enumerate(zip(control_ops, control_lump_diags)):
            if M_k.shape[0] != self.num_state_dof:
                raise ValueError(
                    f"control_ops[{k}] must have {self.num_state_dof} rows; "
                    f"got {M_k.shape}."
                )
            n_c_k = int(M_k.shape[1])
            lump_vec = as_vector(lump_k)
            if lump_vec.shape[0] != n_c_k:
                raise ValueError(
                    f"control_lump_diags[{k}] length {lump_vec.shape[0]} must "
                    f"match block size {n_c_k}."
                )
            block_sizes.append(n_c_k)
            normalized_diags.append(lump_vec)

        self.control_ops: tuple[SparseMatrix, ...] = tuple(control_ops)
        self.control_lump_diags: tuple[NDArray, ...] = tuple(normalized_diags)
        self.control_block_sizes: tuple[int, ...] = tuple(block_sizes)
        self.num_control_dof: int = int(sum(block_sizes))

        # Per-block control-space Gram (mass) matrices R_k.
        control_mass_mat = list(control_mass_mat)
        if len(control_mass_mat) != len(self.control_ops):
            raise ValueError(
                "control_mass_mat must have one entry per control block "
                f"(got {len(control_mass_mat)}, expected "
                f"{len(self.control_ops)})."
            )
        for k, R_k in enumerate(control_mass_mat):
            n_c_k = self.control_block_sizes[k]
            if R_k.shape != (n_c_k, n_c_k):
                raise ValueError(
                    f"control_mass_mat[{k}] must be square of shape "
                    f"({n_c_k}, {n_c_k}); got {R_k.shape}."
                )
        self.mass_mat_control_space: tuple[SparseMatrix, ...] = tuple(
            control_mass_mat
        )

        # Adjoint operator: explicit when supplied, otherwise lazy transpose.
        self._adjoint_lhs_mat = adjoint_lhs_mat
        if adjoint_lhs_mat is not None and adjoint_lhs_mat.shape != self.lhs_mat.shape:
            raise ValueError(
                f"adjoint_lhs_mat must have shape {self.lhs_mat.shape}; "
                f"got {adjoint_lhs_mat.shape}."
            )

        # Cache for the horizontally-stacked control operator (built lazily).
        self._control_op_stacked: Optional[SparseMatrix] = None
        # Cache for concatenated control lump (length num_control_dof).
        self._control_lump_concat: Optional[NDArray] = None

    # ------------------------------------------------------------------
    # Adjoint operator
    # ------------------------------------------------------------------
    @property
    def adjoint_lhs_mat(self) -> SparseMatrix:
        # Memoised so that consumers caching by matrix identity (e.g.
        # ``BlkBidiagSweep.set_matrix``) see a stable object; a fresh
        # ``self.lhs_mat.T`` view on every access would invalidate those caches.
        if self._adjoint_lhs_mat is None:
            self._adjoint_lhs_mat = self.lhs_mat.T
        return self._adjoint_lhs_mat

    # ------------------------------------------------------------------
    # Stacked control operator
    # ------------------------------------------------------------------
    @property
    def control_op_stacked(self) -> SparseMatrix:
        '''Horizontally stacked control operator [M_1, ..., M_K] (cached).'''
        if self._control_op_stacked is None:
            if len(self.control_ops) == 1:
                self._control_op_stacked = self.control_ops[0]
            else:
                self._control_op_stacked = scipy.sparse.hstack(
                    self.control_ops, format="csr"
                )
        return self._control_op_stacked

    @property
    def control_lump_concat(self) -> NDArray:
        '''Concatenated control-side lump vector (length num_control_dof).'''
        if self._control_lump_concat is None:
            self._control_lump_concat = np.concatenate(
                [np.asarray(d).reshape(-1) for d in self.control_lump_diags]
            )
        return self._control_lump_concat

    @property
    def control_block_starts(self) -> tuple[int, ...]:
        '''Starting offsets (index) of each control block in the concatenated layout.'''
        starts: list[int] = []
        offset = 0
        for n_c_k in self.control_block_sizes:
            starts.append(offset)
            offset += n_c_k
        return tuple(starts)

    # ------------------------------------------------------------------
    # Control-coupling apply
    # ------------------------------------------------------------------
    def split_control(self, u_concat: NDArray) -> list[NDArray]:
        u_vec = as_vector(u_concat)
        if u_vec.shape[0] != self.num_control_dof:
            raise ValueError(
                f"control vector length {u_vec.shape[0]} must equal "
                f"num_control_dof {self.num_control_dof}."
            )
        out: list[NDArray] = []
        offset = 0
        for n_c_k in self.control_block_sizes:
            out.append(u_vec[offset:offset + n_c_k])
            offset += n_c_k
        return out

    def apply_control(self, u_concat: NDArray) -> NDArray:
        '''Compute sum_k M_k u_k for the concatenated control vector.'''
        return np.asarray(self.control_op_stacked @ as_vector(u_concat)).reshape(-1)

    def apply_control_T(self, p: NDArray) -> NDArray:
        '''Compute the concatenation of [M_k^T p]_k.'''
        return np.asarray(self.control_op_stacked.T @ as_vector(p)).reshape(-1)

    # ------------------------------------------------------------------
    # Cached direct factorizations  (default_solver in {'direct','cholmod'})
    #
    # The stateless factorization kernels live in :mod:`ocpde.linalg.direct`;
    # the methods below add only this instance's caching of the factors.
    # ------------------------------------------------------------------
    def _forward_factor(self) -> Callable[[NDArray], NDArray]:
        '''Cached direct solve closure for ``K`` (built once, reused).'''
        fac = self._factor_forward
        if fac is None:
            fac, self._chol_ok = direct_factor(
                self.lhs_mat, self.default_solver)
            self._factor_forward = fac
        return fac

    def _adjoint_factor(self) -> Callable[[NDArray], NDArray]:
        '''Cached direct solve closure for ``K^T`` (built once, reused).

        Under ``'cholmod'`` the SPD operator satisfies ``K^T = K``, so the
        single Cholesky factor of ``K`` is reused; only the umfpack fallback
        (or ``'direct'``) factors ``K^T`` separately.
        '''
        fac = self._factor_adjoint
        if fac is None:
            if self.default_solver == "cholmod":
                fwd = self._forward_factor()     # builds the factor + sets _chol_ok
                if self._chol_ok:
                    fac = fwd                    # SPD: K^T = K, reuse one factor
            if fac is None:
                fac = lu_factor(self.adjoint_lhs_mat)
            self._factor_adjoint = fac
        return fac

    # ------------------------------------------------------------------
    # Forward solve (state from control)
    # ------------------------------------------------------------------
    def solve(self, control: NDArray, tol: float = 1e-12) -> NDArray:
        '''Solve ``K y = sum_k M_k u_k + f`` for the concatenated control ``u``.

        Resolution order:

        1. ``self.solver(u)`` if a full forward solver hook is supplied
           (exact by contract -- e.g. a user-wired block backend);
        2. otherwise the affine right-hand side ``sum_k M_k u_k + f`` is
           formed and handed to :meth:`state_solve`, which drives the
           cached direct factor (``default_solver in {"direct", "cholmod"}``)
           or a preconditioned / unpreconditioned GMRES to convergence
           (``rtol=tol``).

        Delegating the homogeneous-operator solve to :meth:`state_solve`
        guarantees that a wired ``precond`` is *iterated to convergence*
        rather than applied a single time: ``solve`` returns the exact
        discrete state ``K^{-1}(M u + f)``, not a one-cycle approximation.
        '''
        u_vec = as_vector(control)
        if u_vec.shape[0] != self.num_control_dof:
            raise ValueError(
                f"control length {u_vec.shape[0]} must equal num_control_dof "
                f"{self.num_control_dof}."
            )
        if self.solver is not None:
            sol = as_vector(self.solver(u_vec))
            if sol.shape[0] != self.num_state_dof:
                raise ValueError("solver(u) length must match num_state_dof.")
            return sol
        rhs = self.apply_control(u_vec) + self.rhs_vec
        return as_vector(self.state_solve(rhs, tol=tol))

    # ------------------------------------------------------------------
    # Adjoint solve
    # ------------------------------------------------------------------
    @staticmethod
    def _scipy_iter_solve(A, rhs, M_linop, tol):
        '''Run GMRES for ``A x = rhs`` with optional left preconditioner.

        GMRES is used (rather than CG) because the stacked parabolic
        operator and many adjoint operators are non-symmetric.  Tries
        ``rtol`` first (SciPy >= 1.12) and falls back to ``tol``.
        '''
        try:
            sol, _ = scipy.sparse.linalg.gmres(
                A, rhs, M=M_linop, rtol=tol, atol=0.0, restart=50, maxiter=2000)
        except TypeError:
            sol, _ = scipy.sparse.linalg.gmres(  # type: ignore[call-arg]
                A, rhs, M=M_linop, tol=tol, restart=50, maxiter=2000)
        return sol

    def adjoint_solve(self, rhs: NDArray, tol: float = 1e-12) -> NDArray:
        '''Solve ``K^T p = rhs`` for given right-hand side.

        Resolution order:

        1. ``self.adjoint_solver(rhs)`` if supplied (user override);
        2. SciPy GMRES on ``adjoint_lhs_mat`` preconditioned by
           ``self.adjoint_precond`` (or ``self.precond`` if absent).  The
           preconditioner is configured with the *forward* matrix
           (``set_matrix(lhs_mat)``): a transpose-role preconditioner
           realises ``K^{-T}`` from forward data itself (see the
           ``adjoint_precond`` contract in the class docstring);
        3. unpreconditioned SciPy GMRES.
        '''
        rhs_vec = as_vector(rhs)
        if rhs_vec.shape[0] != self.num_state_dof:
            raise ValueError(
                f"rhs length {rhs_vec.shape[0]} must equal num_state_dof "
                f"{self.num_state_dof}."
            )
        if self.adjoint_solver is not None:
            sol = as_vector(self.adjoint_solver(rhs_vec))
            if sol.shape[0] != self.num_state_dof:
                raise ValueError(
                    "adjoint_solver(rhs) length must match num_state_dof."
                )
            return sol
        K_T = self.adjoint_lhs_mat
        precond = self.adjoint_precond if self.adjoint_precond is not None else self.precond
        if precond is None and self.default_solver in ("direct", "cholmod"):
            return as_vector(self._adjoint_factor()(rhs_vec))
        M_linop = None
        if precond is not None:
            precond.set_matrix(self.lhs_mat)

            def _apply(v, _p=precond):
                return np.asarray(_p.solve(v.reshape(-1, 1))).reshape(-1)

            M_linop = scipy.sparse.linalg.LinearOperator(
                shape=K_T.shape, matvec=_apply, dtype=K_T.dtype)
        return self._scipy_iter_solve(K_T, rhs_vec, M_linop, tol)

    def state_solve(self, rhs: NDArray, tol: float = 1e-12) -> NDArray:
        '''Solve ``K y = rhs`` for arbitrary right-hand side (no ``f`` added).

        Resolution order:

        1. ``self.state_solver(rhs)`` if supplied (user override);
        2. SciPy GMRES on ``lhs_mat`` preconditioned by ``self.precond``;
        3. unpreconditioned SciPy GMRES.
        '''
        rhs_vec = as_vector(rhs)
        if rhs_vec.shape[0] != self.num_state_dof:
            raise ValueError(
                f"rhs length {rhs_vec.shape[0]} must equal num_state_dof "
                f"{self.num_state_dof}."
            )
        if self.state_solver is not None:
            sol = as_vector(self.state_solver(rhs_vec))
            if sol.shape[0] != self.num_state_dof:
                raise ValueError(
                    "state_solver(rhs) length must match num_state_dof."
                )
            return sol
        if self.precond is None and self.default_solver in ("direct", "cholmod"):
            return as_vector(self._forward_factor()(rhs_vec))
        M_linop = None
        if self.precond is not None:
            self.precond.set_matrix(self.lhs_mat)

            def _apply(v, _p=self.precond):
                return np.asarray(_p.solve(v.reshape(-1, 1))).reshape(-1)

            M_linop = scipy.sparse.linalg.LinearOperator(
                shape=self.lhs_mat.shape, matvec=_apply, dtype=self.lhs_mat.dtype)
        return self._scipy_iter_solve(self.lhs_mat, rhs_vec, M_linop, tol)
