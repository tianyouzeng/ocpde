import inspect
import warnings

import numpy as np
import scipy.sparse
import scipy.sparse.linalg

from .base import PDEBase
from ...preconditioners.base import Preconditioner
from ...linalg.direct import direct_factor, lu_factor
from ...utils.vector import as_vector

from typing import Optional, Sequence
from collections.abc import Callable
from numpy.typing import NDArray
from ...utils.typing import SparseMatrix


def _hook_accepted_kwargs(
    fn: Callable, names: tuple[str, ...] = ("y0", "tol", "max_iter")
) -> tuple[str, ...]:
    '''Which of ``names`` the hook ``fn`` accepts as keyword arguments.

    A ``**kwargs`` parameter accepts all of them; positional-only parameters
    that merely *share* a name (``def hook(u, y0, /)``) cannot receive a
    keyword argument and are excluded.  Signature introspection is done once
    at construction (never per call), and deliberately without a try/except
    around the *call* -- that would mask TypeErrors raised inside the hook
    itself.  Unintrospectable callables get the empty tuple (called as
    ``fn(u)``).
    '''
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return ()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return tuple(names)
    kw_kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY)
    return tuple(
        n for n in names if n in params and params[n].kind in kw_kinds
    )


class PDENonlinear(PDEBase):
    '''
    A discretized parameterized nonlinear PDE.  The constraint may be given
    in the *partial-linear* form

        K y - sum_k M_k u_k + e(y, u) = rhs_vec,

    which exposes the affine part (linear state operator ``K = lhs_mat``, control
    operators ``M_k = control_ops[k]``, source ``rhs_vec``) separately from the
    nonlinear remainder ``e(y, u)``.  The constructor immediately collapses
    this into the single residual every solver consumes,

        E(y, u) = e(y, u) + K y - sum_k M_k u_k - rhs_vec = 0,

    so ``residual`` / ``jac_state`` / ``jac_control`` below always denote ``E``
    and its Jacobians (the solvers never see the split; ``E_y = e_y + K``,
    ``E_{u_k} = e_{u_k} - M_k``).  The affine pieces are kept as records --
    :attr:`linear_state_op`, :attr:`linear_control_ops`, :attr:`rhs_vec`,
    :attr:`nonlinear_residual_fn`, ... -- for structure-aware lowerings such as
    the spacetime semi-implicit (IMEX) Euler scheme.  When no affine part is
    supplied (``lhs_mat = control_ops = rhs_vec = None``, the default) the
    remainder *is* the full residual, ``E == e``: the plain ``e(y, u) = 0`` form.

    Here ``y`` is the state (length ``num_state_dof``) and the control is the
    concatenation of ``K`` blocks ``u = [u_1, ..., u_K]`` (block ``k`` has size
    ``n_{c,k}``).  A linear PDE is exactly
    ``lhs_mat=K, control_ops=[M_k], rhs_vec=f`` with a zero remainder
    (equivalently the affine part folded into ``e`` with no split).

    The discrete residual ``e`` and its derivatives are supplied as callables of
    ``(y, u)`` (and, for the second derivatives, contracted with the adjoint
    ``p``).  Only the *adjoint-contracted* second derivatives are ever needed:

        H_yy(p) = sum_m p_m d^2 e_m / dy dy   (the (1,1) Lagrangian-Hessian term)
        H_yu(p) = sum_m p_m d^2 e_m / dy du
        H_uu(p) = sum_m p_m d^2 e_m / du du

    These are single sparse matrices (never a 3-tensor); for a PDE linear in the
    corresponding variable the block is ``None`` (treated as zero).

    Parameters
    ----------
    num_state_dof : int
        Dimension of the discrete state space.
    residual : callable ``(y, u) -> e``
        Discrete remainder residual ``e(y, u)``, length ``num_state_dof``.
        This is the part *not* captured by the affine ``K``/``M_k``/``rhs_vec``;
        with no affine part supplied it is the full residual.  Required.
    jac_state : callable ``(y, u) -> e_y`` or None
        Remainder state Jacobian ``de/dy`` as a square sparse matrix
        ``(num_state_dof, num_state_dof)``; changes every Newton step in general.
        Pass ``None`` when the remainder is affine in ``y`` (then ``E_y = K`` and
        ``lhs_mat`` is required).
    jac_control : callable ``(y, u) -> [e_u^(1), ..., e_u^(K)]`` or None
        Per-block remainder control Jacobian ``de/du_k`` as sparse matrices, each
        of shape ``(num_state_dof, n_{c,k})``.  Sign convention: it is ``de/du``
        (so the collapsed ``E_{u_k} = e_{u_k} - M_k``).  Pass ``None`` when the
        remainder is affine in ``u`` (then ``E_{u_k} = -M_k`` and
        ``control_ops`` is required).
    control_block_sizes : sequence[int]
        Sizes ``n_{c,k}`` of the control blocks.
    state_lump_diag : NDArray
        Lumped diagonal of the state-side mass matrix, length ``num_state_dof``.
    control_lump_diags : sequence[NDArray]
        Per-block lumped diagonals of the control mass matrices.
    control_mass_mat : sequence[SparseMatrix]
        Per-block control-space Gram/mass matrices ``R_k`` of shape
        ``(n_{c,k}, n_{c,k})`` -- the box-multiplier coupling (the ``R`` of the
        control-stationarity row ``J_u + E_u^T p + R mu = 0``).
    hess_state_state, hess_state_control, hess_control_control : callable, optional
        Adjoint-contracted constraint Hessians ``(y, u, p) -> H_..(p)`` as sparse
        matrices.  ``None`` (default) means the PDE is affine in the corresponding
        variable pair and that block is zero.
    hess_state_state_lump, hess_state_control_lump, hess_control_control_lump : callable, optional
        Optional *lumped diagonals* ``(y, u, p) -> diag NDArray`` of the same
        adjoint-contracted constraint Hessians, used only by the (1,1)-(2,2)
        Lagrangian-Hessian preconditioners (the floored absolute-value
        surrogate and the matched Schur).  Lengths: ``num_state_dof``
        (``yy``), ``num_control_dof`` (``uu``), and ``num_state_dof`` (``yu`` -- the
        diagonal of ``H_yu`` for an aligned single-block distributed control,
        ``num_control_dof == num_state_dof``).  ``None`` (default) means "no lump":
        the preconditioner falls back to the diagonal of the assembled
        ``hess_*`` block (never a correctness requirement).  A non-diagonal
        ``H_yu`` (e.g. consistent mass) may be summarised by its row-sum lump
        here.
    state_solver : callable ``(u) -> y``, optional
        User override for the full nonlinear forward solve ``E(y, u) = 0``.
        When its signature also accepts the keyword arguments ``y0`` (warm
        start), ``tol`` and/or ``max_iter`` (or ``**kwargs``),
        :meth:`state_solve` forwards the resolved values; a hook without these
        keywords is called as ``fn(u)``.
    linearized_state_solver : callable ``(y, u, rhs) -> delta``, optional
        User override for the linearized state solve ``E_y(y, u) delta = rhs``
        at the linearization point ``(y, u)``.  The point is passed explicitly
        (``E_y`` changes every Newton step), so the same hook stays correct as
        the iteration moves -- e.g. a cached block factorization of ``E_y``.
        When set it is used both by :meth:`linearized_state_solve` and by the
        inner Newton step of :meth:`state_solve`; otherwise
        ``linearized_state_precond`` / ``default_solver`` drive that inner
        linear solve.
    adjoint_solver : callable ``(y, u, rhs) -> p``, optional
        User override for the linear adjoint solve ``E_y(y, u)^T p = rhs`` at the
        linearization point ``(y, u)`` (passed explicitly, like
        ``linearized_state_solver``).
    linearized_state_precond : Preconditioner, optional
        Preconditioner for ``E_y``-like systems (the linearized state operator).
        Used by :meth:`linearized_state_solve` / the inner Newton of
        :meth:`state_solve`, as the :meth:`adjoint_solve` fallback, and by the
        solvers' inner Schur preconditioners (configured per step via
        ``set_matrix``).
    adjoint_precond : Preconditioner, optional
        Transpose preconditioner for ``E_y^T``-like systems (needed when ``E_y``
        is non-symmetric, e.g. advection / stacked backward-Euler).  It is
        configured from the forward matrix (``set_matrix`` receives ``E_y``).
    default_solver : {'iterative', 'direct', 'cholmod'}, optional
        Fallback used by :meth:`state_solve` / :meth:`adjoint_solve` for the inner
        linear solves when no solver closure / preconditioner is wired.  The
        factorizations are *not* cached across calls (the Jacobian changes every
        linearization point).
    state_newton_max_iter : int, optional
        Maximum iterations of the built-in damped-Newton :meth:`state_solve`.
    state_newton_tol : float, optional
        Residual tolerance of the built-in :meth:`state_solve`.
    lhs_mat : SparseMatrix, optional
        The linear state operator ``K`` (square ``num_state_dof``) of the
        partial-linear form, folded into ``E_y = e_y + K``.  ``None`` (default)
        means no linear state part.  Kept as :attr:`linear_state_op`.
        (Pass by keyword.)
    control_ops : sequence[SparseMatrix], optional
        The linear control operators ``[M_1, ..., M_K]``, each of shape
        ``(num_state_dof, n_{c,k})``, folded into ``E_{u_k} = e_{u_k} - M_k``.
        ``None`` (default) means no linear control part.  Kept as
        :attr:`linear_control_ops`.
    rhs_vec : NDArray, optional
        The affine source ``f`` (length ``num_state_dof``), folded into
        ``E = e + K y - sum_k M_k u_k - rhs_vec``.  Additive with any source
        already inside ``residual``: put each physical source term in exactly
        one place.  ``None`` (default) means no separate source.  Kept as
        :attr:`rhs_vec`.
    '''

    def __init__(
        self,
        num_state_dof: int,
        residual: Callable[[NDArray, NDArray], NDArray],
        jac_state: Optional[Callable[[NDArray, NDArray], SparseMatrix]],
        jac_control: Optional[
            Callable[[NDArray, NDArray], Sequence[SparseMatrix]]],
        control_block_sizes: Sequence[int],
        state_lump_diag: NDArray,
        control_lump_diags: Sequence[NDArray],
        control_mass_mat: Sequence[SparseMatrix],
        hess_state_state: Optional[
            Callable[[NDArray, NDArray, NDArray], SparseMatrix]] = None,
        hess_state_control: Optional[
            Callable[[NDArray, NDArray, NDArray], SparseMatrix]] = None,
        hess_control_control: Optional[
            Callable[[NDArray, NDArray, NDArray], SparseMatrix]] = None,
        hess_state_state_lump: Optional[
            Callable[[NDArray, NDArray, NDArray], NDArray]] = None,
        hess_state_control_lump: Optional[
            Callable[[NDArray, NDArray, NDArray], NDArray]] = None,
        hess_control_control_lump: Optional[
            Callable[[NDArray, NDArray, NDArray], NDArray]] = None,
        state_solver: Optional[Callable[[NDArray], NDArray]] = None,
        linearized_state_solver: Optional[
            Callable[[NDArray, NDArray, NDArray], NDArray]] = None,
        adjoint_solver: Optional[
            Callable[[NDArray, NDArray, NDArray], NDArray]] = None,
        linearized_state_precond: Optional[Preconditioner] = None,
        adjoint_precond: Optional[Preconditioner] = None,
        default_solver: str = "iterative",
        state_newton_max_iter: int = 50,
        state_newton_tol: float = 1e-10,
        lhs_mat: Optional[SparseMatrix] = None,
        control_ops: Optional[Sequence[SparseMatrix]] = None,
        rhs_vec: Optional[NDArray] = None,
    ):
        self.num_state_dof = int(num_state_dof)
        # Raw remainder callables; the collapsed E-callables self.residual_fn /
        # jac_state_fn / jac_control_fn are built at the end of __init__, after
        # the control bookkeeping.
        self._nl_residual_fn = residual
        self._nl_jac_state_fn = jac_state
        self._nl_jac_control_fn = jac_control
        self.state_solver = state_solver
        # Which of (y0, tol, max_iter) the hook accepts -- introspected once
        # here, never per state_solve call.
        self._state_solver_fwd_kwargs: tuple[str, ...] = (
            () if state_solver is None else _hook_accepted_kwargs(state_solver))
        self.linearized_state_solver = linearized_state_solver
        self.adjoint_solver = adjoint_solver
        self.linearized_state_precond = linearized_state_precond
        self.adjoint_precond = adjoint_precond

        if default_solver not in ("iterative", "direct", "cholmod"):
            raise ValueError(
                f"default_solver must be 'iterative', 'direct' or 'cholmod'; "
                f"got {default_solver!r}."
            )
        self.default_solver = default_solver
        self.state_newton_max_iter = int(state_newton_max_iter)
        self.state_newton_tol = float(state_newton_tol)

        # ---- control block bookkeeping ----
        block_sizes = [int(n) for n in control_block_sizes]
        if len(block_sizes) == 0:
            raise ValueError("control_block_sizes must contain at least one block.")
        control_lump_diags = list(control_lump_diags)
        if len(control_lump_diags) != len(block_sizes):
            raise ValueError(
                "control_lump_diags and control_block_sizes must have the "
                "same length."
            )
        normalized_diags: list[NDArray] = []
        for k, (n_c_k, lump_k) in enumerate(zip(block_sizes, control_lump_diags)):
            lump_vec = as_vector(lump_k)
            if lump_vec.shape[0] != n_c_k:
                raise ValueError(
                    f"control_lump_diags[{k}] length {lump_vec.shape[0]} must "
                    f"match block size {n_c_k}."
                )
            normalized_diags.append(lump_vec)

        self.control_block_sizes: tuple[int, ...] = tuple(block_sizes)
        self.control_lump_diags: tuple[NDArray, ...] = tuple(normalized_diags)
        self.num_control_dof: int = int(sum(block_sizes))

        self.state_lump_diag = as_vector(state_lump_diag)
        if self.state_lump_diag.shape[0] != self.num_state_dof:
            raise ValueError("state_lump_diag length must match num_state_dof.")

        control_mass_mat = list(control_mass_mat)
        if len(control_mass_mat) != len(block_sizes):
            raise ValueError(
                "control_mass_mat must have one entry per control block "
                f"(got {len(control_mass_mat)}, expected {len(block_sizes)})."
            )
        for k, R_k in enumerate(control_mass_mat):
            n_c_k = self.control_block_sizes[k]
            if R_k.shape != (n_c_k, n_c_k):
                raise ValueError(
                    f"control_mass_mat[{k}] must be square of shape "
                    f"({n_c_k}, {n_c_k}); got {R_k.shape}."
                )
        self.mass_mat_control_space: tuple[SparseMatrix, ...] = tuple(
            control_mass_mat)

        # Contracted constraint Hessians; default to the zero block.
        self._hess_yy_fn = hess_state_state
        self._hess_yu_fn = hess_state_control
        self._hess_uu_fn = hess_control_control

        # Optional lumped diagonals of the contracted Hessians (preconditioner
        # only; ``None`` => fall back to the assembled-block diagonal).
        self._hess_yy_lump_fn = hess_state_state_lump
        self._hess_yu_lump_fn = hess_state_control_lump
        self._hess_uu_lump_fn = hess_control_control_lump

        self._control_lump_concat: Optional[NDArray] = None

        # ---- partial-linear structure records (K, M_k, rhs_vec) ----------
        if residual is None:
            raise ValueError(
                "residual (the nonlinear remainder e) is required.")

        self._linear_lhs_mat: Optional[SparseMatrix] = None
        if lhs_mat is not None:
            K = scipy.sparse.csr_matrix(lhs_mat)
            if K.shape != (self.num_state_dof, self.num_state_dof):
                raise ValueError(
                    f"lhs_mat must be square of shape "
                    f"({self.num_state_dof}, {self.num_state_dof}); "
                    f"got {K.shape}.")
            self._linear_lhs_mat = K

        self._linear_control_ops: Optional[tuple[SparseMatrix, ...]] = None
        if control_ops is not None:
            ops = [scipy.sparse.csr_matrix(M) for M in control_ops]
            if len(ops) != len(self.control_block_sizes):
                raise ValueError(
                    f"control_ops must have one entry per control block "
                    f"({len(self.control_block_sizes)}); got {len(ops)}.")
            for k, (M_k, n_c_k) in enumerate(
                    zip(ops, self.control_block_sizes)):
                if M_k.shape != (self.num_state_dof, n_c_k):
                    raise ValueError(
                        f"control_ops[{k}] must have shape "
                        f"({self.num_state_dof}, {n_c_k}); got {M_k.shape}.")
            self._linear_control_ops = tuple(ops)

        self._rhs_vec: Optional[NDArray] = None
        if rhs_vec is not None:
            f = as_vector(rhs_vec)
            if f.shape[0] != self.num_state_dof:
                raise ValueError(
                    f"rhs_vec length {f.shape[0]} must equal num_state_dof "
                    f"{self.num_state_dof}.")
            self._rhs_vec = f

        # Lazily memoized transposes of the constant operators (built on first
        # use by the split-aware ``apply_jac_state_T`` / ``apply_jac_control_T``;
        # the records themselves are read-only).
        self._linear_lhs_mat_T: Optional[SparseMatrix] = None
        self._linear_control_ops_stacked_T: Optional[SparseMatrix] = None

        # A None Jacobian must be backed by the corresponding linear operator.
        if jac_state is None and self._linear_lhs_mat is None:
            raise ValueError(
                "jac_state=None requires lhs_mat (the linear state operator "
                "K).")
        if jac_control is None and self._linear_control_ops is None:
            raise ValueError(
                "jac_control=None requires control_ops (the linear control "
                "operators M_k).")

        self._build_collapsed_callables()

    # ------------------------------------------------------------------
    # Collapse  K y - sum_k M_k u_k + e(y, u) - rhs_vec  into E(y, u)
    # ------------------------------------------------------------------
    def _build_collapsed_callables(self) -> None:
        '''Assemble the collapsed residual/Jacobian callables E(y, u).

        Sets ``self.residual_fn`` / ``jac_state_fn`` / ``jac_control_fn`` to the
        callables the solvers consume:

            E(y, u)      = e(y, u) + K y - sum_k M_k u_k - rhs_vec
            E_y(y, u)    = e_y(y, u) + K
            E_{u_k}(y,u) = e_{u_k}(y, u) - M_k

        with each affine term dropped when its operator is ``None``.  When no
        affine part is present at all (and both remainder Jacobians are given)
        the raw callables are used verbatim.
        '''
        K = self._linear_lhs_mat
        Ms = self._linear_control_ops
        f = self._rhs_vec
        residual = self._nl_residual_fn
        jac_state = self._nl_jac_state_fn
        jac_control = self._nl_jac_control_fn
        has_linear = (K is not None) or (Ms is not None) or (f is not None)

        if not has_linear:
            # E == e.  A None remainder Jacobian is impossible here (validated
            # against the linear operators in __init__), so both are callables.
            self.residual_fn = residual
            self.jac_state_fn = jac_state
            self.jac_control_fn = jac_control
            return

        starts = self.control_block_starts
        sizes = self.control_block_sizes
        n_blocks = len(sizes)

        def residual_fn(y, u, _res=residual, _K=K, _Ms=Ms, _f=f,
                        _starts=starts, _sizes=sizes):
            val = as_vector(_res(y, u))
            if _K is not None:
                val = val + np.asarray(_K @ as_vector(y)).reshape(-1)
            if _Ms is not None:
                u_v = as_vector(u)
                for M_k, s, sz in zip(_Ms, _starts, _sizes):
                    val = val - np.asarray(M_k @ u_v[s:s + sz]).reshape(-1)
            if _f is not None:
                val = val - _f
            return val

        def jac_state_fn(y, u, _js=jac_state, _K=K):
            if _js is None:
                return _K
            base = _js(y, u)
            if _K is None:
                return base
            return (scipy.sparse.csr_matrix(base) + _K).tocsr()

        def jac_control_fn(y, u, _jc=jac_control, _Ms=Ms, _nb=n_blocks):
            base = list(_jc(y, u)) if _jc is not None else [None] * _nb
            if len(base) != _nb:
                raise ValueError(
                    f"jac_control returned {len(base)} block(s); expected one "
                    f"per control block ({_nb}).")
            out: list[SparseMatrix] = []
            for k in range(_nb):
                b = base[k]
                M_k = _Ms[k] if _Ms is not None else None
                if M_k is None:
                    out.append(b)
                elif b is None:
                    out.append((-M_k).tocsr())
                else:
                    out.append((scipy.sparse.csr_matrix(b) - M_k).tocsr())
            return out

        self.residual_fn = residual_fn
        self.jac_state_fn = jac_state_fn
        self.jac_control_fn = jac_control_fn

    # ------------------------------------------------------------------
    # Read-only access to the partial-linear structure records
    # ------------------------------------------------------------------
    @property
    def linear_state_op(self) -> Optional[SparseMatrix]:
        '''The linear state operator ``K`` (or None if fully nonlinear).'''
        return self._linear_lhs_mat

    @property
    def linear_control_ops(self) -> Optional[tuple[SparseMatrix, ...]]:
        '''The linear control operators ``(M_1, ..., M_K)`` (or None).'''
        return self._linear_control_ops

    @property
    def rhs_vec(self) -> Optional[NDArray]:
        '''The affine source ``f`` (or None).'''
        return self._rhs_vec

    @property
    def nonlinear_residual_fn(self):
        '''The nonlinear-remainder residual callable ``e(y, u)``.'''
        return self._nl_residual_fn

    @property
    def nonlinear_jac_state_fn(self):
        '''The remainder state-Jacobian callable ``e_y(y, u)`` (or None).'''
        return self._nl_jac_state_fn

    @property
    def nonlinear_jac_control_fn(self):
        '''The remainder control-Jacobian callable ``[e_{u_k}]`` (or None).'''
        return self._nl_jac_control_fn

    @property
    def has_linear_part(self) -> bool:
        '''Whether any affine piece (K, M_k, rhs_vec) was supplied.'''
        return (self._linear_lhs_mat is not None
                or self._linear_control_ops is not None
                or self._rhs_vec is not None)

    # ------------------------------------------------------------------
    # Read-only access to the second-derivative callables (None => the PDE
    # is affine in that variable pair and the block is zero).  Used e.g. by
    # the spacetime lowering to skip absent blocks without assembling zeros
    # through lagrangian_hess_blocks.
    # ------------------------------------------------------------------
    @property
    def hess_state_state_fn(self):
        '''The ``hess_state_state`` callable (or None).'''
        return self._hess_yy_fn

    @property
    def hess_state_control_fn(self):
        '''The ``hess_state_control`` callable (or None).'''
        return self._hess_yu_fn

    @property
    def hess_control_control_fn(self):
        '''The ``hess_control_control`` callable (or None).'''
        return self._hess_uu_fn

    @property
    def hess_state_state_lump_fn(self):
        '''The ``hess_state_state_lump`` callable (or None).'''
        return self._hess_yy_lump_fn

    @property
    def hess_state_control_lump_fn(self):
        '''The ``hess_state_control_lump`` callable (or None).'''
        return self._hess_yu_lump_fn

    @property
    def hess_control_control_lump_fn(self):
        '''The ``hess_control_control_lump`` callable (or None).'''
        return self._hess_uu_lump_fn

    # ------------------------------------------------------------------
    # Concatenated control bookkeeping
    # ------------------------------------------------------------------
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
        '''Starting offsets of each control block in the concatenated layout.'''
        starts: list[int] = []
        offset = 0
        for n_c_k in self.control_block_sizes:
            starts.append(offset)
            offset += n_c_k
        return tuple(starts)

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

    # ------------------------------------------------------------------
    # Residual and Jacobians
    # ------------------------------------------------------------------
    def residual(self, y: NDArray, u: NDArray) -> NDArray:
        '''Discrete state residual ``E(y, u)`` (length num_state_dof).'''
        e = as_vector(self.residual_fn(as_vector(y), as_vector(u)))
        if e.shape[0] != self.num_state_dof:
            raise ValueError(
                f"residual(y, u) length {e.shape[0]} must equal num_state_dof "
                f"{self.num_state_dof}."
            )
        return e

    def jac_state(self, y: NDArray, u: NDArray) -> SparseMatrix:
        '''State Jacobian ``E_y(y, u)`` (square, num_state_dof).'''
        E_y = self.jac_state_fn(as_vector(y), as_vector(u))
        if E_y.shape != (self.num_state_dof, self.num_state_dof):
            raise ValueError(
                f"jac_state must have shape "
                f"({self.num_state_dof}, {self.num_state_dof}); got {E_y.shape}."
            )
        return E_y

    def jac_control(self, y: NDArray, u: NDArray) -> list[SparseMatrix]:
        '''Per-block control Jacobian ``[E_u^(k)(y, u)]`` (each N_y x n_{c,k}).'''
        blocks = list(self.jac_control_fn(as_vector(y), as_vector(u)))
        if len(blocks) != len(self.control_block_sizes):
            raise ValueError(
                f"jac_control must return {len(self.control_block_sizes)} "
                f"blocks; got {len(blocks)}."
            )
        for k, (E_u_k, n_c_k) in enumerate(zip(blocks, self.control_block_sizes)):
            if E_u_k.shape != (self.num_state_dof, n_c_k):
                raise ValueError(
                    f"jac_control()[{k}] must have shape "
                    f"({self.num_state_dof}, {n_c_k}); got {E_u_k.shape}."
                )
        return blocks

    def jac_control_stacked(self, y: NDArray, u: NDArray) -> SparseMatrix:
        '''Horizontally stacked control Jacobian ``[E_u^(1), ..., E_u^(K)]``.'''
        blocks = self.jac_control(y, u)
        if len(blocks) == 1:
            return scipy.sparse.csr_matrix(blocks[0])
        return scipy.sparse.hstack(blocks, format="csr")

    def apply_jac_state_T(self, y: NDArray, u: NDArray, p: NDArray) -> NDArray:
        '''Compute ``E_y(y, u)^T p`` (length num_state_dof).

        With a linear state operator ``K`` the product is
        ``K^T p + e_y(y, u)^T p`` with the transpose of the constant ``K``
        memoized; without the split it is ``jac_state(y, u).T @ p``.  Both
        paths are exact (they differ only in floating-point summation order).
        '''
        p_v = as_vector(p)
        if p_v.shape[0] != self.num_state_dof:
            raise ValueError(
                f"adjoint vector length {p_v.shape[0]} must equal "
                f"num_state_dof {self.num_state_dof}.")
        if self._linear_lhs_mat is None:
            return np.asarray(self.jac_state(y, u).T @ p_v).reshape(-1)
        if self._linear_lhs_mat_T is None:
            self._linear_lhs_mat_T = scipy.sparse.csr_matrix(
                self._linear_lhs_mat.T)
        out = np.asarray(self._linear_lhs_mat_T @ p_v).reshape(-1)
        if self._nl_jac_state_fn is not None:
            B = self._nl_jac_state_fn(as_vector(y), as_vector(u))
            if B.shape != (self.num_state_dof, self.num_state_dof):
                raise ValueError(
                    f"jac_state must have shape "
                    f"({self.num_state_dof}, {self.num_state_dof}); "
                    f"got {B.shape}.")
            out = out + np.asarray(B.T @ p_v).reshape(-1)
        return out

    def apply_jac_control_T(self, y: NDArray, u: NDArray, p: NDArray) -> NDArray:
        '''Compute ``E_u(y, u)^T p`` (concatenated, length num_control_dof).

        With linear control operators ``M_k`` the product is
        ``-M^T p + e_u(y, u)^T p`` with the stacked transpose of the constant
        ``M`` memoized (``None`` remainder blocks contribute zero); without the
        split it uses the collapsed stacked Jacobian.
        '''
        p_v = as_vector(p)
        if self._linear_control_ops is None:
            E_u = self.jac_control_stacked(y, u)
            return np.asarray(E_u.T @ p_v).reshape(-1)
        if self._linear_control_ops_stacked_T is None:
            stacked = (self._linear_control_ops[0]
                       if len(self._linear_control_ops) == 1
                       else scipy.sparse.hstack(self._linear_control_ops,
                                                format="csr"))
            self._linear_control_ops_stacked_T = scipy.sparse.csr_matrix(
                stacked.T)
        out = -np.asarray(self._linear_control_ops_stacked_T @ p_v).reshape(-1)
        if self._nl_jac_control_fn is not None:
            blocks = list(self._nl_jac_control_fn(as_vector(y), as_vector(u)))
            if len(blocks) != len(self.control_block_sizes):
                raise ValueError(
                    f"jac_control returned {len(blocks)} block(s); expected "
                    f"one per control block "
                    f"({len(self.control_block_sizes)}).")
            offset = 0
            for k, (B, n_c_k) in enumerate(
                    zip(blocks, self.control_block_sizes)):
                if B is not None:
                    if B.shape != (self.num_state_dof, n_c_k):
                        raise ValueError(
                            f"jac_control()[{k}] must have shape "
                            f"({self.num_state_dof}, {n_c_k}); "
                            f"got {B.shape}.")
                    out[offset:offset + n_c_k] += np.asarray(
                        B.T @ p_v).reshape(-1)
                offset += n_c_k
        return out

    # ------------------------------------------------------------------
    # Adjoint-contracted constraint Hessians (Lagrangian-Hessian terms)
    # ------------------------------------------------------------------
    def _zero_block(self, rows: int, cols: int) -> SparseMatrix:
        return scipy.sparse.csr_matrix((rows, cols))

    def lagrangian_hess_blocks(
        self, y: NDArray, u: NDArray, p: NDArray
    ) -> tuple[SparseMatrix, SparseMatrix, SparseMatrix]:
        '''Return ``(H_yy(p), H_yu(p), H_uu(p))`` as sparse matrices.

        Each ``H_..(p) = sum_m p_m d^2 e_m / d. d.`` is the adjoint-contracted
        constraint Hessian.  A ``None`` callable yields the zero block of the
        appropriate shape (the PDE is affine in that variable pair).
        '''
        y_v, u_v, p_v = as_vector(y), as_vector(u), as_vector(p)
        N_y, N_u = self.num_state_dof, self.num_control_dof

        if self._hess_yy_fn is not None:
            H_yy = self._hess_yy_fn(y_v, u_v, p_v)
            if H_yy.shape != (N_y, N_y):
                raise ValueError(
                    f"hess_state_state must have shape ({N_y}, {N_y}); "
                    f"got {H_yy.shape}.")
        else:
            H_yy = self._zero_block(N_y, N_y)

        if self._hess_yu_fn is not None:
            H_yu = self._hess_yu_fn(y_v, u_v, p_v)
            if H_yu.shape != (N_y, N_u):
                raise ValueError(
                    f"hess_state_control must have shape ({N_y}, {N_u}); "
                    f"got {H_yu.shape}.")
        else:
            H_yu = self._zero_block(N_y, N_u)

        if self._hess_uu_fn is not None:
            H_uu = self._hess_uu_fn(y_v, u_v, p_v)
            if H_uu.shape != (N_u, N_u):
                raise ValueError(
                    f"hess_control_control must have shape ({N_u}, {N_u}); "
                    f"got {H_uu.shape}.")
        else:
            H_uu = self._zero_block(N_u, N_u)

        return H_yy, H_yu, H_uu

    def lagrangian_hess_lumps(
        self, y: NDArray, u: NDArray, p: NDArray
    ) -> tuple[Optional[NDArray], Optional[NDArray], Optional[NDArray]]:
        '''Return the *lumped diagonals* ``(h_yy, h_yu, h_uu)`` of the
        adjoint-contracted constraint Hessians, or ``None`` per block.

        Each entry is the value of the corresponding ``hess_*_lump`` callback (a
        diagonal vector ``= diag(H_..(p))``) when supplied, else ``None`` -- in
        which case the caller substitutes the diagonal of the assembled
        :meth:`lagrangian_hess_blocks` block.  Used only by the (1,1)-(2,2)
        preconditioners; ``None`` is always a valid answer.

        Lengths: ``h_yy`` -> ``num_state_dof``, ``h_uu`` -> ``num_control_dof``,
        ``h_yu`` -> ``num_state_dof`` (the diagonal of ``H_yu`` for an aligned
        single-block distributed control, ``num_control_dof == num_state_dof``).
        '''
        y_v, u_v, p_v = as_vector(y), as_vector(u), as_vector(p)
        N_y, N_u = self.num_state_dof, self.num_control_dof

        def _checked(fn, expected_len, name):
            if fn is None:
                return None
            vec = as_vector(fn(y_v, u_v, p_v))
            if vec.shape[0] != expected_len:
                raise ValueError(
                    f"{name} must have length {expected_len}; got {vec.shape[0]}.")
            return vec

        h_yy = _checked(self._hess_yy_lump_fn, N_y, "hess_state_state_lump")
        h_uu = _checked(self._hess_uu_lump_fn, N_u, "hess_control_control_lump")
        # The yu lump is the diagonal of an (N_y, N_u) block: only meaningful for
        # an aligned single-block distributed control (N_u == N_y).
        h_yu = _checked(self._hess_yu_lump_fn, N_y, "hess_state_control_lump")
        return h_yy, h_yu, h_uu

    # ------------------------------------------------------------------
    # Inner linear solve for a given (assembled) operator
    # ------------------------------------------------------------------
    def _linear_solve(
        self,
        mat: SparseMatrix,
        rhs: NDArray,
        precond: Optional[Preconditioner],
        tol: float,
    ) -> NDArray:
        '''Solve ``mat x = rhs`` with the configured fallback.

        Used by :meth:`state_solve` (inner Newton system on ``E_y``).  No
        factorization is cached: the operator changes every linearization point.
        '''
        rhs_vec = as_vector(rhs)
        if precond is None and self.default_solver in ("direct", "cholmod"):
            fac, _ = direct_factor(mat, self.default_solver)
            return as_vector(fac(rhs_vec))
        M_linop = None
        if precond is not None:
            precond.set_matrix(mat)

            def _apply(v, _p=precond):
                return np.asarray(_p.solve(v.reshape(-1, 1))).reshape(-1)

            M_linop = scipy.sparse.linalg.LinearOperator(
                shape=mat.shape, matvec=_apply, dtype=np.float64)
        try:
            sol, info = scipy.sparse.linalg.gmres(
                mat, rhs_vec, M=M_linop, rtol=tol, atol=0.0,
                restart=50, maxiter=2000)
        except TypeError:
            sol, info = scipy.sparse.linalg.gmres(  # type: ignore[call-arg]
                mat, rhs_vec, M=M_linop, tol=tol, restart=50, maxiter=2000)
        if info != 0:
            # info > 0: the relative tolerance was not reached within maxiter.
            warnings.warn(
                f"PDENonlinear: GMRES on the linearized state "
                f"operator E_y did not reach rtol={tol:.1e} "
                f"(info={info}, restart=50, maxiter=2000).",
                RuntimeWarning, stacklevel=2)
        return as_vector(sol)

    # ------------------------------------------------------------------
    # Nonlinear forward solve (state from control) -- damped Newton
    # ------------------------------------------------------------------
    def state_solve(
        self,
        control: NDArray,
        y0: Optional[NDArray] = None,
        tol: Optional[float] = None,
        max_iter: Optional[int] = None,
        verbose: bool = False,
    ) -> NDArray:
        '''Solve ``E(y, control) = 0`` for the state ``y`` (damped Newton).'''

        u_vec = as_vector(control)
        if u_vec.shape[0] != self.num_control_dof:
            raise ValueError(
                f"control length {u_vec.shape[0]} must equal num_control_dof "
                f"{self.num_control_dof}."
            )
        tol = self.state_newton_tol if tol is None else float(tol)
        max_iter = self.state_newton_max_iter if max_iter is None else int(max_iter)

        if self.state_solver is not None:
            resolved = {"y0": y0, "tol": tol, "max_iter": max_iter}
            kwargs = {n: resolved[n] for n in self._state_solver_fwd_kwargs}
            sol = as_vector(self.state_solver(u_vec, **kwargs))
            if sol.shape[0] != self.num_state_dof:
                raise ValueError("state_solver(u) length must match num_state_dof.")
            return sol

        y = np.zeros(self.num_state_dof) if y0 is None else as_vector(y0).copy()

        r = self.residual(y, u_vec)
        r_norm = float(np.linalg.norm(r))
        for it in range(max_iter):
            if verbose:
                print(f"    [state_solve Newton it {it:02d}]  ||e||={r_norm:.3e}")
            if r_norm <= tol:
                break
            delta = self.linearized_state_solve(y, u_vec, -r, tol=1e-12)
            # Damped backtracking on ||E||.
            t = 1.0
            while t > 1e-6:
                y_trial = y + t * delta
                r_trial = self.residual(y_trial, u_vec)
                if float(np.linalg.norm(r_trial)) < (1.0 - 1e-4 * t) * r_norm:
                    break
                t *= 0.5
            y = y + t * delta
            r = self.residual(y, u_vec)
            r_norm = float(np.linalg.norm(r))
        if not (r_norm <= tol):   # 'not <=' also catches NaN
            warnings.warn(
                f"PDENonlinear.state_solve: damped Newton did not "
                f"reach tol={tol:.1e} within max_iter={max_iter} iterations "
                f"(final ||E(y,u)||_2 = {r_norm:.3e}); raise "
                f"state_newton_max_iter, pass a warm-start y0 or wire a "
                f"state_solver hook.",
                RuntimeWarning, stacklevel=2)
        return y

    # ------------------------------------------------------------------
    # Linearized state solve (forward system E_y delta = rhs at (y, u))
    # ------------------------------------------------------------------
    def linearized_state_solve(
        self, y: NDArray, u: NDArray, rhs: NDArray, tol: float = 1e-12
    ) -> NDArray:
        '''Solve the linearized state system ``E_y(y, u) delta = rhs``.

        Used by the inner Newton step of :meth:`state_solve`.
        Resolution order:

        1. ``self.linearized_state_solver(y, u, rhs)`` if supplied (user
           override, e.g. a cached block factorization of ``E_y``; it owns its
           own accuracy, so ``tol`` is ignored);
        2. otherwise :meth:`_linear_solve` on the assembled ``E_y(y, u)`` -- the
           direct factor (``default_solver in {"direct", "cholmod"}``) or
           ``linearized_state_precond``-preconditioned GMRES to ``rtol=tol``.
        '''
        rhs_vec = as_vector(rhs)
        if rhs_vec.shape[0] != self.num_state_dof:
            raise ValueError(
                f"rhs length {rhs_vec.shape[0]} must equal num_state_dof "
                f"{self.num_state_dof}."
            )
        if self.linearized_state_solver is not None:
            sol = as_vector(
                self.linearized_state_solver(as_vector(y), as_vector(u), rhs_vec))
            if sol.shape[0] != self.num_state_dof:
                raise ValueError(
                    "linearized_state_solver(y, u, rhs) length must match "
                    "num_state_dof.")
            return sol
        E_y = self.jac_state(y, u)
        return self._linear_solve(E_y, rhs_vec, self.linearized_state_precond, tol=tol)

    # ------------------------------------------------------------------
    # Adjoint solve (linear, at the linearization point (y, u))
    # ------------------------------------------------------------------
    def adjoint_solve(
        self, y: NDArray, u: NDArray, rhs: NDArray, tol: float = 1e-12
    ) -> NDArray:
        '''Solve the linear adjoint system ``E_y(y, u)^T p = rhs``.'''
        rhs_vec = as_vector(rhs)
        if rhs_vec.shape[0] != self.num_state_dof:
            raise ValueError(
                f"rhs length {rhs_vec.shape[0]} must equal num_state_dof "
                f"{self.num_state_dof}."
            )
        if self.adjoint_solver is not None:
            sol = as_vector(
                self.adjoint_solver(as_vector(y), as_vector(u), rhs_vec))
            if sol.shape[0] != self.num_state_dof:
                raise ValueError(
                    "adjoint_solver(y, u, rhs) length must match num_state_dof.")
            return sol
        E_y = self.jac_state(y, u)
        E_y_T = scipy.sparse.csr_matrix(E_y).T.tocsr()
        precond = (self.adjoint_precond if self.adjoint_precond is not None
                   else self.linearized_state_precond)
        if precond is None and self.default_solver in ("direct", "cholmod"):
            fac = lu_factor(E_y_T)
            return as_vector(fac(rhs_vec))
        # Transpose-role preconditioner is configured with the forward matrix.
        M_linop = None
        if precond is not None:
            precond.set_matrix(E_y)

            def _apply(v, _p=precond):
                return np.asarray(_p.solve(v.reshape(-1, 1))).reshape(-1)

            M_linop = scipy.sparse.linalg.LinearOperator(
                shape=E_y_T.shape, matvec=_apply, dtype=np.float64)
        try:
            sol, info = scipy.sparse.linalg.gmres(
                E_y_T, rhs_vec, M=M_linop, rtol=tol, atol=0.0,
                restart=50, maxiter=2000)
        except TypeError:
            sol, info = scipy.sparse.linalg.gmres(  # type: ignore[call-arg]
                E_y_T, rhs_vec, M=M_linop, tol=tol, restart=50, maxiter=2000)
        if info != 0:
            # An inexact adjoint silently corrupts any downstream reduced
            # gradient, so surface it.
            warnings.warn(
                f"PDENonlinear: GMRES on the adjoint operator "
                f"E_y^T did not reach rtol={tol:.1e} (info={info}, "
                f"restart=50, maxiter=2000).",
                RuntimeWarning, stacklevel=2)
        return as_vector(sol)
