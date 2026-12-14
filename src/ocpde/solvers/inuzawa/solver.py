"""Inexact Uzawa solver for linear-PDE OCPs with a control box.

Solves ``min J(y, u)  s.t.  K y = M u + f,  a <= u <= b`` with
``M u = sum_k M_k u_k`` on ``[y | u | p]``.  With SPD maps ``W`` (control),
``D`` (state), ``Q_B`` (dual) and step sizes ``alpha_u, alpha_y, alpha_p``, one
sweep is

    u^{k+1} = clip(u^k - alpha_u W^{-1} (J_u(y^k, u^k) - M^T p^k), a, b),
    y^{k+1} = y^k - alpha_y D^{-1} (J_y(y^k, u^k) + K^T p^k),
    p^{k+1} = p^k + alpha_p Q_B^{-1} (K y^{k+1} - M u^{k+1} - f).

Both primal updates read the old iterate; the dual update reads the new
primals.  For a convex ``J`` the sweep converges when ``diag(W, D)`` majorizes
the primal Hessian near the optimum and ``Q_B`` majorizes the Schur complement.
The defaults target a quadratic ``J``: for ``W`` and ``D`` the row sums and the
diagonal of the assembled masses, or validated Hessian lumps; for ``Q_B`` the
matched-Schur factor on ``pde.precond``
(:meth:`InexactUzawaLinear._build_preconditioners`).  Any slot without a
default falls back to the identity, which usually diverges with the default
step sizes.

The native stop tests each KKT block in ``L^inf``, with ``r_u = J_u - M^T p``
reduced to its sign-violating part where ``u`` sits on a bound, against

    Ref_y = ||p||_1 / N_y,    Ref_p = 1,
    Ref_u = (||u||_1 + ||u + mu/c||_1) / (2 N_u),

with ``mu = (M^T p - J_u) / m_L`` from the lumped control mass ``m_L``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping
from typing import Optional, Union

import numpy as np
import scipy.sparse

from numpy.typing import NDArray
from typing import Literal

from ...linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ...problems.discrete import OCProblem
from ...problems.objective.quadratic import QuadObjective
from ..base import Solver, require_no_state_constraint
from ..callback import Callback, CallbackList
from ...utils.stopping import is_converged, relative_quantity
from ...utils.vector import as_vector
from ..kkt_hilbert import KKTStopCrit, make_kkt_criterion


_DEFAULT_CONTROL_STEP = 1.0
_DEFAULT_STATE_STEP = 0.5
_DEFAULT_ADJOINT_STEP = 0.5


def _row_sum_abs(A) -> NDArray:
    """Return the row sums of ``|A_ij|``."""
    if scipy.sparse.issparse(A):
        abs_A = A.copy()
        abs_A.data = np.abs(abs_A.data)
        return np.asarray(abs_A.sum(axis=1)).reshape(-1)
    return np.asarray(np.abs(np.asarray(A)).sum(axis=1)).reshape(-1)


def _is_diagonally_dominant(A, tol: float = 1e-10) -> bool:
    """Return whether ``A`` is weakly diagonally dominant by rows.

    Row ``i`` passes when ``|A_ii| + tol max(1, |A_ii|) >= sum_{j != i} |A_ij|``.
    """
    if scipy.sparse.issparse(A):
        diag = np.asarray(A.diagonal(), dtype=np.float64).reshape(-1)
    else:
        diag = np.asarray(np.diag(np.asarray(A)), dtype=np.float64).reshape(-1)
    abs_diag = np.abs(diag)
    off_diag_row_sum = _row_sum_abs(A) - abs_diag
    return bool(
        np.all(abs_diag + tol * np.maximum(1.0, abs_diag) >= off_diag_row_sum)
    )


def _is_lump_dominant(
    A_lump: NDArray, A_matrix, tol: float = 1e-10
) -> bool:
    """Return whether ``diag(A_lump) - A`` is weakly diagonally dominant.

    With ``A_lump >= diag(A)`` this makes ``diag(A_lump)`` a majorant of a
    symmetric ``A``; the test itself does not check that sign.
    """
    lump = np.asarray(A_lump, dtype=np.float64).reshape(-1)
    if scipy.sparse.issparse(A_matrix):
        B = scipy.sparse.diags(lump) - A_matrix
    else:
        B = np.diag(lump) - np.asarray(A_matrix)
    return _is_diagonally_dominant(B, tol=tol)


class InexactUzawaLinear(Solver):
    """Inexact Uzawa solver for linear-PDE OCPs with a control box.

    :meth:`solve` returns ``[y | u | p]`` (length ``2*N_y + N_u``), with ``u``
    concatenated over ``pde.control_block_sizes``.  The box is enforced by the
    clip in the control update, so no multiplier is stored; without a box the
    clip is skipped.  Every :meth:`solve` restarts from ``iter_init``, and a
    solve that reaches ``max_iter`` with a user preconditioner warns.
    ``stop_reason`` is ``"converged"``, ``"max_iter"`` or ``"callback"``.

    Parameters
    ----------
    problem : OCProblem
        Problem with a linear PDE; the control box is optional and a state
        constraint is rejected.
    iter_init : NDArray | dict, optional
        Initial ``[y, u, p]``, or a dict with any of ``y, u, p`` (missing
        blocks zero).  Zeros by default.
    max_iter : int
        Maximum number of sweeps.
    rtol : float
        Relative tolerance of the test ``residual <= max(rtol * ref, atol)``.
    atol : float
        Absolute floor of that test.
    control_step_size : float
        Step ``alpha_u`` of the control update.
    state_step_size : float
        Step ``alpha_y`` of the state update.
    adjoint_step_size : float
        Step ``alpha_p`` of the dual update.
    control_precond : callable, optional
        Map ``r -> W^{-1} r``; ``None`` builds the default.
    state_precond : callable, optional
        Map ``r -> D^{-1} r``; ``None`` builds the default.
    schur_precond : callable, optional
        Map ``r -> Q_B^{-1} r``; ``None`` builds the matched-Schur factor on
        ``pde.precond`` (identity when it is not wired).
    stop_criterion : {"kkt", "iterate", "both"}
        ``"kkt"``: the test of ``kkt_residual_mode``.  ``"iterate"``: every
        block ``b`` of ``(y, u, p)`` satisfies
        ``||b_new - b_old||_2 <= max(rtol ||b_new||_2, atol)``.  ``"both"``:
        either.
    verbose : bool
        Per-iteration printing.
    kkt_residual_mode : {"native", "hilbert", "linear"}
        KKT test: the native per-block test (module docstring), the
        function-space KKT criterion, or its linear-PDE variant with state
        reference ``||K y|| + ||M u|| + ||f||``.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of the ``"hilbert"``/``"linear"`` criterion.
    complementarity_scale : float
        Step ``c`` of the native reference ``Ref_u`` and of the KKT control
        block ``u - clip(u + mu/c)`` of the ``"hilbert"``/``"linear"``
        criterion.
    callbacks : iterable of Callback
        Observers of the run (:mod:`ocpde.solvers.callback`).
        ``on_iteration`` gets ``[y, u, p]`` after sweep ``k``;
        ``relative_residual``, ``metrics`` and ``last_kkt`` hold its stopping
        test.
    """

    _VALID_STOP_CRITERIA = ("kkt", "iterate", "both")

    def __init__(
        self,
        problem: OCProblem,
        iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]] = None,
        max_iter: int = 1000,
        rtol: float = 1e-6,
        atol: float = 0.0,
        control_step_size: float = _DEFAULT_CONTROL_STEP,
        state_step_size: float = _DEFAULT_STATE_STEP,
        adjoint_step_size: float = _DEFAULT_ADJOINT_STEP,
        control_precond: Optional[Callable[[NDArray], NDArray]] = None,
        state_precond: Optional[Callable[[NDArray], NDArray]] = None,
        schur_precond: Optional[Callable[[NDArray], NDArray]] = None,
        stop_criterion: Literal["kkt", "iterate", "both"] = "kkt",
        verbose: bool = True,
        kkt_residual_mode: str = "native",
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        complementarity_scale: float = 1.0,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ):
        require_no_state_constraint(problem, "InexactUzawaLinear")
        self.problem = problem
        self._callbacks = CallbackList(callbacks)
        self.num_state_dof = problem.pde.num_state_dof
        self.num_control_dof = problem.pde.num_control_dof
        self.control_block_sizes = problem.pde.control_block_sizes
        self._iter_size = 2 * self.num_state_dof + self.num_control_dof

        self.max_iter = int(max_iter)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.verbose = bool(verbose)

        self.control_step_size = float(control_step_size)
        self.state_step_size = float(state_step_size)
        self.adjoint_step_size = float(adjoint_step_size)
        # self._user_picked_stepsize = not (
        #     self.control_step_size == _DEFAULT_CONTROL_STEP
        #     and self.state_step_size == _DEFAULT_STATE_STEP
        #     and self.adjoint_step_size == _DEFAULT_ADJOINT_STEP
        # )

        self.stop_criterion = self._normalize_stop_criterion(stop_criterion)

        self._user_control_precond = control_precond
        self._user_state_precond = state_precond
        self._user_schur_precond = schur_precond
        self._user_provided_all_precond = all(
            p is not None
            for p in (control_precond, state_precond, schur_precond)
        )
        self._user_provided_any_precond = any(
            p is not None
            for p in (control_precond, state_precond, schur_precond)
        )

        # Used only by the default matched-Schur Q_B.
        self.l1_mat_precond = problem.pde.precond
        self.l1_mat_precond_T = problem.pde.adjoint_precond
        self.l1_mat_cache: dict = {}
        self._s_diag: Optional[NDArray] = None
        self._w_over_sigma: Optional[NDArray] = None

        self.iter_init = self._normalize_iter_init(iter_init)

        if not problem.obj.is_obj_hess_const and not self._user_provided_all_precond:
            warnings.warn(
                "InexactUzawaLinear: the objective Hessian is not constant, so "
                "the default preconditioners fall back to the identity; supply "
                "control_precond, state_precond and schur_precond.",
                UserWarning,
                stacklevel=2,
            )

        # Built once: the defaults are constant for a quadratic J.
        (
            self._control_precond_apply,
            self._state_precond_apply,
            self._schur_precond_apply,
        ) = self._build_preconditioners()

        self.converged: Optional[bool] = None
        self.stop_reason: Optional[str] = None
        self.last_iter: Optional[int] = None
        self.num_iters: int = 0
        self.iter: NDArray = self.iter_init.copy()
        self.last_kkt = None
        self.relative_residual: Optional[float] = None
        self.metrics: dict[str, float] = {}

        if kkt_residual_mode not in ("native", "hilbert", "linear"):
            raise ValueError(
                f"kkt_residual_mode must be 'native', 'hilbert' or 'linear'; "
                f"got {kkt_residual_mode!r}."
            )
        self.kkt_residual_mode = kkt_residual_mode
        self.complementarity_scale = float(complementarity_scale)
        self._hilbert_criterion: Optional[KKTStopCrit] = (
            make_kkt_criterion(
                kkt_residual_mode,
                problem,
                inner_product=inner_product,
                complementarity_scale=complementarity_scale,
                callbacks=self._callbacks, owner=self,
            )
            if kkt_residual_mode in ("hilbert", "linear")
            else None
        )

    # ------------------------------------------------------------------
    # Stop-criterion validation
    # ------------------------------------------------------------------
    @classmethod
    def _normalize_stop_criterion(cls, value: str) -> str:
        """Return ``stop_criterion`` validated and lower-cased."""
        if not isinstance(value, str) or value.lower() not in cls._VALID_STOP_CRITERIA:
            raise ValueError(
                f"stop_criterion must be one of {cls._VALID_STOP_CRITERIA}; "
                f"got {value!r}."
            )
        return value.lower()

    # ------------------------------------------------------------------
    # Iterate slicing and initial iterate
    # ------------------------------------------------------------------
    def _slice_solution(
        self, w: NDArray
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Return the blocks ``(y, u, p)`` of a flat iterate."""
        v = as_vector(w)
        if v.shape[0] != self._iter_size:
            raise ValueError(
                f"iterate length must be {self._iter_size}; got {v.shape[0]}."
            )
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        return v[:N_y], v[N_y:N_y + N_u], v[N_y + N_u:]

    def _normalize_iter_init(
        self, iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]]
    ) -> NDArray:
        """Return the initial iterate as a flat vector (zeros for ``None``)."""
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        if iter_init is None:
            return np.zeros(self._iter_size, dtype=np.float64)
        if isinstance(iter_init, Mapping):
            allowed = {"y", "u", "p"}
            extra = set(iter_init.keys()) - allowed
            if extra:
                raise ValueError(
                    f"iter_init dict has unknown keys {sorted(extra)}; "
                    f"accepted keys are {sorted(allowed)}."
                )
            y = as_vector(iter_init["y"]) if "y" in iter_init else np.zeros(N_y)
            u = as_vector(iter_init["u"]) if "u" in iter_init else np.zeros(N_u)
            p = as_vector(iter_init["p"]) if "p" in iter_init else np.zeros(N_y)
            if y.shape[0] != N_y:
                raise ValueError(
                    f"iter_init['y'] must have length {N_y}; got {y.shape[0]}."
                )
            if u.shape[0] != N_u:
                raise ValueError(
                    f"iter_init['u'] must have length {N_u}; got {u.shape[0]}."
                )
            if p.shape[0] != N_y:
                raise ValueError(
                    f"iter_init['p'] must have length {N_y}; got {p.shape[0]}."
                )
            return np.concatenate([y, u, p]).astype(np.float64, copy=False)
        arr = as_vector(iter_init).copy()
        if arr.shape[0] != self._iter_size:
            raise ValueError(
                f"iter_init array length must be 2*N_y + N_u = "
                f"{self._iter_size}; got {arr.shape[0]}."
            )
        return arr.astype(np.float64, copy=False)

    # ------------------------------------------------------------------
    # Preconditioners: user callables, else defaults
    # ------------------------------------------------------------------
    def _build_preconditioners(
        self,
    ) -> tuple[
        Callable[[NDArray], NDArray],
        Callable[[NDArray], NDArray],
        Callable[[NDArray], NDArray],
    ]:
        """Return the applies of ``W^{-1}``, ``D^{-1}`` and ``Q_B^{-1}``.

        A user callable wins.  Otherwise, in order: a
        ``QuadObjective`` uses its assembled masses for ``W`` and
        ``D``; a constant block-diagonal Hessian uses its lumps when they pass
        :func:`_is_lump_dominant`; ``Q_B`` is the matched-Schur factor when
        both lumps and ``pde.precond`` exist; any remaining slot is the
        identity, with a warning.
        """
        # Evaluation point of the lump callables.
        y0, u0, _ = self._slice_solution(self.iter_init)

        obj = self.problem.obj
        is_quad_obj = isinstance(obj, QuadObjective)
        is_const_blockdiag = bool(
            obj.is_obj_hess_const and obj.is_obj_hess_block_diagonal
        )

        if self._user_control_precond is not None:
            control_apply: Callable[[NDArray], NDArray] = self._user_control_precond
            control_source = "user"
        else:
            control_apply, control_source = self._default_control_precond(
                is_quad_obj, is_const_blockdiag, y0, u0
            )

        if self._user_state_precond is not None:
            state_apply: Callable[[NDArray], NDArray] = self._user_state_precond
            state_source = "user"
        else:
            state_apply, state_source = self._default_state_precond(
                is_quad_obj, is_const_blockdiag, y0, u0
            )

        if self._user_schur_precond is not None:
            schur_apply: Callable[[NDArray], NDArray] = self._user_schur_precond
            schur_source = "user"
        else:
            schur_apply, schur_source = self._default_schur_precond(
                is_quad_obj, is_const_blockdiag, y0, u0
            )

        identity_sources = {"identity-fallback"}
        any_identity = (
            control_source in identity_sources
            or state_source in identity_sources
            or schur_source in identity_sources
        )
        if any_identity:
            warnings.warn(
                "InexactUzawaLinear: no default preconditioner fits a slot, so "
                "it falls back to the identity; supply control_precond, "
                "state_precond and schur_precond or tune the step sizes.",
                UserWarning,
                stacklevel=3,
            )

        self._control_precond_source = control_source
        self._state_precond_source = state_source
        self._schur_precond_source = schur_source

        return control_apply, state_apply, schur_apply

    def _default_control_precond(
        self,
        is_quad_obj: bool,
        is_const_blockdiag: bool,
        y0: NDArray,
        u0: NDArray,
    ) -> tuple[Callable[[NDArray], NDArray], str]:
        """Return the default ``W^{-1}`` apply and its source label."""
        obj = self.problem.obj

        if is_quad_obj:
            assert isinstance(obj, QuadObjective)  # for type narrowing
            # J_uu_lump = np.asarray(
            #     obj.aggregate_control_lump, dtype=np.float64
            # ).reshape(-1)

            # Row sums of the assembled mass, not the stored lump: a custom
            # lump may fail to majorize J_uu.
            if (obj.aggregate_control_mass.data >= 0).all() and _is_diagonally_dominant(obj.aggregate_control_mass):
                J_uu_row_sum = np.asarray(obj.aggregate_control_mass.sum(axis=1)).reshape(-1)
                # if np.any(J_uu_row_sum <= 0.0):
                #     raise ValueError(
                #         "InexactUzawaLinear default control preconditioner: "
                #         "aggregate_control_mass has non-positive entries."
                #     )
                inv = 1.0 / J_uu_row_sum
                return (lambda r: as_vector(r) * inv), "quad-obj-lump"

        if (
            is_const_blockdiag
            and obj.obj_hess_control_control_lump is not None
        ):
            J_uu_lump = as_vector(obj.obj_hess_control_control_lump(y0, u0))
            J_uu = obj.obj_hess_control_control(y0, u0)
            if J_uu_lump.shape[0] == self.num_control_dof and _is_lump_dominant(
                J_uu_lump, J_uu
            ):
                if np.all(J_uu_lump > 1e-12):
                    inv = 1.0 / J_uu_lump
                    return (lambda r: as_vector(r) * inv), "const-blockdiag-lump"

        return (lambda r: as_vector(r).copy()), "identity-fallback"

    def _default_state_precond(
        self,
        is_quad_obj: bool,
        is_const_blockdiag: bool,
        y0: NDArray,
        u0: NDArray,
    ) -> tuple[Callable[[NDArray], NDArray], str]:
        """Return the default ``D^{-1}`` apply and its source label."""
        obj = self.problem.obj

        if is_quad_obj:
            assert isinstance(obj, QuadObjective)  # for type narrowing
            if _is_diagonally_dominant(obj.aggregate_state_mass):
                J_yy_diag = np.asarray(
                    obj.aggregate_state_mass.diagonal(), dtype=np.float64
                ).reshape(-1)
                if np.all(J_yy_diag > 1e-12):
                    inv = 1.0 / J_yy_diag
                    return (lambda r: as_vector(r) * inv), "quad-obj-lump"

        if (
            is_const_blockdiag
            and obj.obj_hess_state_state_lump is not None
        ):
            J_yy_lump = as_vector(obj.obj_hess_state_state_lump(y0, u0))
            J_yy = obj.obj_hess_state_state(y0, u0)
            if J_yy_lump.shape[0] == self.num_state_dof and _is_lump_dominant(
                J_yy_lump, J_yy
            ):
                if np.all(J_yy_lump > 1e-12):
                    inv = 1.0 / J_yy_lump
                    return (lambda r: as_vector(r) * inv), "const-blockdiag-lump"

        return (lambda r: as_vector(r).copy()), "identity-fallback"

    def _default_schur_precond(
        self,
        is_quad_obj: bool,
        is_const_blockdiag: bool,
        y0: NDArray,
        u0: NDArray,
    ) -> tuple[Callable[[NDArray], NDArray], str]:
        """Return the default ``Q_B^{-1}`` apply and its source label.

        The matched-Schur factor needs a constant block-diagonal Hessian with
        both lumps and ``pde.precond``; otherwise ``Q_B`` is the identity.
        """
        obj = self.problem.obj
        can_build_pw = (
            is_const_blockdiag
            and obj.obj_hess_state_state_lump is not None
            and obj.obj_hess_control_control_lump is not None
            and self.l1_mat_precond is not None
        )
        if not can_build_pw:
            if self.l1_mat_precond is None and (is_quad_obj or is_const_blockdiag):
                warnings.warn(
                    "InexactUzawaLinear: pde.precond is not wired, so Q_B falls "
                    "back to the identity; wire pde.precond or pass "
                    "schur_precond.",
                    UserWarning,
                    stacklevel=4,
                )
            return (lambda r: as_vector(r).copy()), "identity-fallback"

        self._build_pearson_wathen_schur(y0, u0)
        return (self._apply_pearson_wathen_schur, "pearson-wathen")

    # ------------------------------------------------------------------
    # Matched-Schur factor
    # ------------------------------------------------------------------
    def _build_pearson_wathen_schur(self, y: NDArray, u: NDArray) -> None:
        """Build ``L_sym = D_s K D_s + diag(tau)`` and hand it to ``pde.precond``.

        With the lumps ``J_uu``, ``J_yy``, ``b = sum_k (M_k o M_k) 1`` and
        ``a = sum_k (M_k o M_k) J_uu^{-1}``: ``w = b / a`` (its mean where
        ``a = 0``), ``sigma = sqrt(w / J_yy)``, ``tau = sqrt(w a)`` and
        ``D_s = diag(sqrt(sigma))``.
        """
        assert self.problem.obj.obj_hess_state_state_lump is not None
        assert self.problem.obj.obj_hess_control_control_lump is not None
        assert self.l1_mat_precond is not None
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        starts = self.problem.pde.control_block_starts

        J_uu_concat = as_vector(
            self.problem.obj.obj_hess_control_control_lump(y, u)
        )
        J_yy_vec = as_vector(
            self.problem.obj.obj_hess_state_state_lump(y, u)
        )
        if J_uu_concat.shape[0] != N_u:
            raise ValueError(
                f"obj_hess_control_control_lump must have length N_u={N_u}; "
                f"got {J_uu_concat.shape[0]}."
            )
        if J_yy_vec.shape[0] != N_y:
            raise ValueError(
                f"obj_hess_state_state_lump must have length N_y={N_y}; "
                f"got {J_yy_vec.shape[0]}."
            )
        if np.any(J_uu_concat <= 0.0):
            raise ValueError(
                "InexactUzawaLinear: obj_hess_control_control_lump must be "
                "strictly positive for the matched-Schur factor."
            )

        inv_Juu = 1.0 / J_uu_concat
        beta = np.zeros(N_y, dtype=np.float64)
        alpha = np.zeros(N_y, dtype=np.float64)
        for k, n_c_k in enumerate(self.control_block_sizes):
            sl = slice(starts[k], starts[k] + n_c_k)
            M_k = self.problem.pde.control_ops[k]
            M_k_sq = M_k.multiply(M_k)
            beta += as_vector(M_k_sq @ np.ones(n_c_k))
            alpha += as_vector(M_k_sq @ inv_Juu[sl])

        coupled = alpha > 0.0
        w = np.empty(N_y, dtype=np.float64)
        if np.any(coupled):
            w[coupled] = beta[coupled] / alpha[coupled]
            w_repr = float(np.mean(w[coupled]))
        else:
            w_repr = 1.0
        w[~coupled] = w_repr

        sigma = np.sqrt(w / J_yy_vec)
        tau = np.sqrt(w * np.maximum(alpha, 0.0))

        s_diag = np.sqrt(sigma)
        Ds = scipy.sparse.diags(s_diag)
        mat_l1 = (
            Ds @ self.problem.pde.lhs_mat @ Ds + scipy.sparse.diags(tau)
        )

        # Keep the matrix, not its id(): a reused id would skip set_matrix.
        if self.l1_mat_cache.get("mat") is not mat_l1:
            self.l1_mat_cache.clear()
            self.l1_mat_cache["mat"] = mat_l1
            self.l1_mat_precond.set_matrix(mat_l1)
            if self.l1_mat_precond_T is not None:
                self.l1_mat_precond_T.set_matrix(mat_l1)

        self._s_diag = s_diag
        self._w_over_sigma = w / sigma

    def _apply_pearson_wathen_schur(self, r: NDArray) -> NDArray:
        """Return ``D_s L_sym^{-T} diag(w / sigma) L_sym^{-1} D_s r``.

        Without ``pde.adjoint_precond`` the transpose solve reuses
        ``pde.precond``, which is exact only for a symmetric ``K``.
        """
        assert self.l1_mat_precond is not None
        r_vec = as_vector(r)
        r_scaled = self._s_diag * r_vec
        z_1 = as_vector(
            self.l1_mat_precond.solve(r_scaled.reshape(-1, 1))
        )
        z_mid = self._w_over_sigma * z_1
        if self.l1_mat_precond_T is not None:
            z_2 = as_vector(
                self.l1_mat_precond_T.solve(z_mid.reshape(-1, 1))
            )
        else:
            z_2 = as_vector(
                self.l1_mat_precond.solve(z_mid.reshape(-1, 1))
            )
        return self._s_diag * z_2

    # ------------------------------------------------------------------
    # KKT residual blocks
    # ------------------------------------------------------------------
    def _control_residual(
        self, y: NDArray, u: NDArray, p: NDArray
    ) -> NDArray:
        """Return ``J_u - M^T p``."""
        return (
            as_vector(self.problem.obj.obj_grad_control(y, u))
            - as_vector(self.problem.pde.apply_control_T(p))
        )

    def _state_residual(
        self, y: NDArray, u: NDArray, p: NDArray
    ) -> NDArray:
        """Return ``J_y + K^T p``."""
        return (
            as_vector(self.problem.obj.obj_grad_state(y, u))
            + as_vector(self.problem.pde.adjoint_lhs_mat @ p)
        )

    def _pde_residual(
        self, y: NDArray, u: NDArray
    ) -> NDArray:
        """Return ``K y - M u - f``."""
        return (
            as_vector(self.problem.pde.lhs_mat @ y)
            - as_vector(self.problem.pde.apply_control(u))
            - as_vector(self.problem.pde.rhs_vec)
        )

    # ------------------------------------------------------------------
    # Relaxation steps
    # ------------------------------------------------------------------
    def _step_control(
        self, y: NDArray, u: NDArray, p: NDArray
    ) -> NDArray:
        """Return the clipped control update."""
        r_u = self._control_residual(y, u, p)
        u_new = u - self.control_step_size * self._control_precond_apply(r_u)
        if self.problem.control_constraint is not None:
            lb = np.asarray(
                self.problem.control_constraint.lower_bound
            ).reshape(-1)
            ub = np.asarray(
                self.problem.control_constraint.upper_bound
            ).reshape(-1)
            u_new = np.clip(u_new, lb, ub)
        return u_new

    def _step_state(
        self, y: NDArray, u: NDArray, p: NDArray
    ) -> NDArray:
        """Return the state update."""
        r_y = self._state_residual(y, u, p)
        return y - self.state_step_size * self._state_precond_apply(r_y)

    def _step_adjoint(
        self, y: NDArray, u: NDArray, p: NDArray
    ) -> NDArray:
        """Return the dual update at the new primals ``(y, u)``."""
        r_p = self._pde_residual(y, u)
        return p + self.adjoint_step_size * self._schur_precond_apply(r_p)

    # ------------------------------------------------------------------
    # One sweep
    # ------------------------------------------------------------------
    def step(self, w_prev: NDArray) -> NDArray:
        """Return the iterate after one sweep from ``w_prev``."""
        y, u, p = self._slice_solution(w_prev)
        # Both primal updates read the old iterate; the dual reads the new.
        u_new = self._step_control(y, u, p)
        y_new = self._step_state(y, u, p)
        p_new = self._step_adjoint(y_new, u_new, p)
        return np.concatenate([y_new, u_new, p_new])

    # ------------------------------------------------------------------
    # Convergence criteria
    # ------------------------------------------------------------------
    def _compute_kkt_residual(self, w: NDArray) -> float:
        """Return the ``L^inf`` norm of the bound-clamped KKT residual at ``w``."""
        y, u, p = self._slice_solution(w)
        r_y = self._state_residual(y, u, p)
        r_u = self._control_residual(y, u, p)
        r_p = self._pde_residual(y, u)
        if self.problem.control_constraint is not None:
            lb = np.asarray(
                self.problem.control_constraint.lower_bound
            ).reshape(-1)
            ub = np.asarray(
                self.problem.control_constraint.upper_bound
            ).reshape(-1)
            at_lower = np.abs(u - lb) < 1e-12
            at_upper = np.abs(u - ub) < 1e-12
            r_u[at_lower] = np.minimum(r_u[at_lower], 0.0)
            r_u[at_upper] = np.maximum(r_u[at_upper], 0.0)
        return float(
            np.linalg.norm(np.concatenate([r_y, r_u, r_p]), ord=np.inf)
        )

    def _native_kkt(
        self, w: NDArray, rtol: float, atol: float
    ) -> tuple[bool, float, tuple[float, float, float], float]:
        '''Return ``(converged, max_norm, (n_y, n_u, n_p), max_relative)``.

        Evaluates the native test of the module docstring; ``max_relative`` is
        the largest ``||r_i||_inf / Ref_i``.  A pure query: :meth:`solve`
        assigns :attr:`relative_residual`.
        '''
        y, u, p = self._slice_solution(w)
        r_y = self._state_residual(y, u, p)
        r_u_raw = self._control_residual(y, u, p)
        r_p = self._pde_residual(y, u)
        r_u = r_u_raw.copy()
        if self.problem.control_constraint is not None:
            lb = as_vector(self.problem.control_constraint.lower_bound)
            ub = as_vector(self.problem.control_constraint.upper_bound)
            at_lower = np.abs(u - lb) < 1e-12
            at_upper = np.abs(u - ub) < 1e-12
            r_u[at_lower] = np.minimum(r_u[at_lower], 0.0)
            r_u[at_upper] = np.maximum(r_u[at_upper], 0.0)

        n_y = float(np.linalg.norm(r_y, ord=np.inf))
        n_u = float(np.linalg.norm(r_u, ord=np.inf))
        n_p = float(np.linalg.norm(r_p, ord=np.inf))

        ref_y = float(np.linalg.norm(p, ord=1)) / p.shape[0]
        ref_p = 1.0
        control_lump = as_vector(self.problem.pde.control_lump_concat)
        mu = -r_u_raw / control_lump
        target = u + mu / self.complementarity_scale
        ref_u = (
            float(np.linalg.norm(u, ord=1)) + float(np.linalg.norm(target, ord=1))
        ) / (2 * u.shape[0])
        max_relative = max(
            relative_quantity(n_y, ref_y),
            relative_quantity(n_u, ref_u),
            relative_quantity(n_p, ref_p),
        )

        converged = (
            is_converged(n_y, ref_y, rtol, atol)
            and is_converged(n_u, ref_u, rtol, atol)
            and is_converged(n_p, ref_p, rtol, atol)
        )
        return converged, max(n_y, n_u, n_p), (n_y, n_u, n_p), max_relative

    def _compute_iterate_change(
        self, w_new: NDArray, w_old: NDArray
    ) -> list[tuple[float, float]]:
        """Return ``(||b_new - b_old||_2, ||b_new||_2)`` per block of ``(y, u, p)``."""
        new_blocks = self._slice_solution(w_new)
        old_blocks = self._slice_solution(w_old)
        return [
            (float(np.linalg.norm(a - b)), float(np.linalg.norm(a)))
            for a, b in zip(new_blocks, old_blocks)
        ]

    @staticmethod
    def _max_relative_change(
        iter_blocks: list[tuple[float, float]]
    ) -> float:
        """Return the largest relative block change."""
        return max(
            diff / ref if ref > 0.0 else diff for diff, ref in iter_blocks
        )

    def _is_converged(
        self,
        iter_blocks: list[tuple[float, float]],
        kkt_ok: bool,
    ) -> bool:
        """Return the ``stop_criterion`` decision given the KKT verdict ``kkt_ok``."""
        iter_ok = all(
            is_converged(diff, ref, self.rtol, self.atol)
            for diff, ref in iter_blocks
        )
        if self.stop_criterion == "kkt":
            return kkt_ok
        if self.stop_criterion == "iterate":
            return iter_ok
        return kkt_ok or iter_ok

    # ------------------------------------------------------------------
    # Solve loop
    # ------------------------------------------------------------------
    def solve(self) -> NDArray:
        """Run the sweeps from ``iter_init`` and return the final ``[y, u, p]``."""
        self._callbacks.solve_begin(self)
        iter_current = self.iter_init.copy()
        iter_next = iter_current.copy()
        converged = False
        stopped = False
        for k in range(self.max_iter):
            iter_next = self.step(iter_current)
            iter_blocks = self._compute_iterate_change(iter_next, iter_current)
            iter_diff = self._max_relative_change(iter_blocks)
            y, u, p = self._slice_solution(iter_next)
            if self._hilbert_criterion is not None:
                res = self._hilbert_criterion.evaluate(
                    y, u, p, self.rtol, self.atol
                )
                kkt_res = res.residual
                kkt_ok = res.converged
                kkt_relative = float(res.relative_residual)
                self.last_kkt = res
                kkt_blocks = (
                    float(res.r_y_norm),
                    float(res.r_c_norm),
                    float(res.r_p_norm),
                )
            else:
                kkt_ok, kkt_res, kkt_blocks, kkt_relative = self._native_kkt(
                    iter_next, self.rtol, self.atol
                )
                self.last_kkt = (kkt_ok, kkt_res, kkt_blocks)
            if self.stop_criterion == "kkt":
                relative_residual = kkt_relative
            elif self.stop_criterion == "iterate":
                relative_residual = iter_diff
            else:
                relative_residual = min(kkt_relative, iter_diff)
            self.relative_residual = float(relative_residual)
            self.metrics = {
                "iterate_relative": float(iter_diff),
                "kkt_relative": float(kkt_relative),
                "kkt_residual": float(kkt_res),
                "kkt_res_y": float(kkt_blocks[0]),
                "kkt_res_u": float(kkt_blocks[1]),
                "kkt_res_p": float(kkt_blocks[2]),
            }
            if self.verbose:
                bounds_str = (
                    f"  u∈[{u.min():.4f},{u.max():.4f}]"
                    if self.problem.control_constraint is not None
                    else ""
                )
                print(
                    f"  [InUzawa it {k:02d}]  "
                    f"||Δ||={iter_diff:.3e}  "
                    f"||KKT||={kkt_res:.3e}  "
                    f"||y||={np.linalg.norm(y):.3e}  "
                    f"||u||={np.linalg.norm(u):.3e}  "
                    f"||p||={np.linalg.norm(p):.3e}"
                    + bounds_str
                )
            self.last_iter = k
            converged = self._is_converged(iter_blocks, kkt_ok)
            stopped = self._callbacks.iteration(self, k + 1, iter_next)
            if converged or stopped:
                break
            iter_current = iter_next
        self.converged = converged
        self.stop_reason = ("converged" if converged
                            else "callback" if stopped else "max_iter")
        self.num_iters = 0 if self.last_iter is None else self.last_iter + 1
        self.iter = iter_next.copy()

        if self.stop_reason == "max_iter" and self._user_provided_any_precond:
            warnings.warn(
                "InexactUzawaLinear: no convergence within max_iter; check that "
                "control_precond and state_precond majorize the primal Hessian "
                "and schur_precond the Schur complement.",
                UserWarning,
                stacklevel=2,
            )
        self._callbacks.solve_end(self)
        return iter_next
