r"""SCD1 -- alpha-parametric elliptic state-constrained problem, known solution.

On :math:`\Omega = (0,1)^2`, split at ``x_1 = 0.5`` into ``Omega_L | Omega_R``
with interface ``Gamma``::

    min  1/2 ||y - y_d||^2_{L2} + alpha/2 ||u||^2_{L2}
    s.t. -Delta y + y = u + f  in Omega,  y = 0 on the boundary,
         y >= 0,

with the exact solution (``psi(x_2) = sin(pi x_2) + sin(3 pi x_2)/10``)::

    y*(x) = [sin(pi x_1) + sin(3 pi x_1)] sin(pi x_2)   on Omega_L, 0 elsewhere,
    u*(x) = [sin(pi x_1) - 2/5 x_1 (1 - x_1) |x_1 - 1/2|] psi(x_2),
    p*    = alpha u*,
    <nu, v> = int_{Omega_R} v dx + alpha/5 int_Gamma psi v ds.

Since ``sin(pi x_1) + sin(3 pi x_1) = 4 sin(pi x_1) cos^2(pi x_1)``, the state
is positive on ``Omega_L``, zero on ``Omega_R u Gamma``, and C^1 across the
interface; the bound is active on all of ``Omega_R u Gamma`` and the
multiplier is measure-valued -- Lebesgue density 1 on ``Omega_R`` plus a line
measure of density ``alpha psi / 5`` (total mass ``31 alpha / (75 pi)``) on
``Gamma``.  In the library's sign convention the state multiplier is
``lam = -nu <= 0``.

**alpha-parametrization.**  Only ``p* = alpha u*``, the line component of
``nu`` and two terms of ``y_d`` carry the factor ``alpha``; ``f``, ``y*``,
``u*``, the active set and the unit volume density are alpha-independent, so
the bound stays active with uniform strict complementarity in the volume part
for every ``alpha in [1e-4, 1]``.

**Continuous data, discretized per mesh.**  The data are those of the
continuous problem, bounded and jumping across ``Gamma``::

    f   = -Delta y* + y* - u*,
    y_d = y* + (-Delta p* + p*)_ac - 1_{Omega_R},

where ``(.)_ac`` drops the Dirac that ``-Delta p*`` carries on ``Gamma``
(``u*``'s ``|x_1 - 1/2|`` kink): it is exactly the line part of ``nu``, so the
two cancel in the adjoint equation and ``y_d`` stays in ``L^infty``.  Both are
given in closed form (:func:`source_exact`, :func:`desired_exact`) and every
mesh discretizes them as loads, in the lumped P1 scheme ``K = A + M``
(reaction lumped like the control operator) with lumped tracking and control
masses::

    b_h = (int f phi_j)_j,            M y_dh = (int y_d phi_j)_j,

integrated with the degree-4 Dunavant rule refined onto ``_LOAD_SUBDIV^2``
subtriangles per element.  ``Gamma`` is a mesh line at every level
(``h = 2^-L``), so no element straddles the jump and every quadrature point
lies strictly on one side of it.

The discrete optimum is therefore not known in closed form, and the reported
errors are measured against the solution of the *continuous* problem: on top
of the solver and regularization errors they carry the finite-element
discretization error.  The relative KKT residual is the discrete one: it is
built from the discrete operators and data alone and vanishes at the discrete
optimum.

On a fixed mesh that finite-element error is a constant offset, which hides
what regularization and solver contribute once they fall below it.
``run_cfg["discrete_reference"]`` therefore also measures the errors against
the optimum of the discrete problem itself, solved to round-off by
:func:`_discrete_optimum` -- the limit every regularized solution approaches as
``eps -> 0`` on that mesh (the ``err_*disc_*`` columns; s4's eps study).

``nu_h``, the load of ``nu`` on the P1 hats, is assembled exactly as the
reference of the multiplier diagnostics: the volume part is the full lump on
``Omega_R`` nodes plus half the lump on ``Gamma`` nodes (on this uniform
triangulation an interface hat has exactly half its integral on each side),
and the line part uses the closed form
``int hat_j(t) sin(k pi t) dt = 2 (1 - cos(k pi h)) / ((k pi)^2 h)
sin(k pi t_j)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from ocpde.problems import (
    ControlQuadTerm,
    PDELinear,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)

from experiments.common.errors import field_errors

from .case import StateConstrainedCase
from .spatial import build_dirichlet

_PI = np.pi


@dataclass(frozen=True)
class SCD1Config:
    discret_level: int = 7           # homogeneous Dirichlet: 16129 free DOFs at L=7
    alpha: float = 1.0
    # Also measure the errors against the optimum of this mesh's discrete
    # problem (the ``err_*disc_*`` columns; see build_case).
    discrete_reference: bool = False


# --- exact fields ------------------------------------------------------------
def psi(x2: NDArray) -> NDArray:
    return np.sin(_PI * x2) + np.sin(3 * _PI * x2) / 10


def state_exact(x: NDArray) -> NDArray:
    left = (np.sin(_PI * x[:, 0]) + np.sin(3 * _PI * x[:, 0])) \
        * np.sin(_PI * x[:, 1])
    return np.where(x[:, 0] < 0.5, left, 0.0)


def control_exact(x: NDArray) -> NDArray:
    """Return ``u*``; the adjoint in the library's sign convention is ``alpha u*``."""
    x1 = x[:, 0]
    return (np.sin(_PI * x1) - 0.4 * x1 * (1 - x1) * np.abs(x1 - 0.5)) \
        * psi(x[:, 1])


def source_exact(x: NDArray) -> NDArray:
    """Return ``f = -Delta y* + y* - u*``: bounded, jumps across ``Gamma``.

    On ``Omega_L`` the state is ``g(x_1) sin(pi x_2)`` with
    ``g = sin(pi t) + sin(3 pi t)``, so ``-Delta y* + y* =
    [(2 pi^2 + 1) sin(pi x_1) + (10 pi^2 + 1) sin(3 pi x_1)] sin(pi x_2)``.
    ``y*`` is C^1 across ``Gamma``, so ``-Delta y*`` has no singular part
    there; on ``Omega_R`` the state vanishes and ``f = -u*``.
    """
    x1, x2 = x[:, 0], x[:, 1]
    left = ((2 * _PI ** 2 + 1) * np.sin(_PI * x1)
            + (10 * _PI ** 2 + 1) * np.sin(3 * _PI * x1)) * np.sin(_PI * x2)
    return np.where(x1 < 0.5, left, 0.0) - control_exact(x)


def desired_exact(x: NDArray, alpha: float) -> NDArray:
    """Return ``y_d = y* + alpha (-Delta u* + u*)_ac - 1_{Omega_R}``: bounded, jumps.

    With ``u* = a(x_1) psi(x_2)``, ``a(t) = sin(pi t) - 2/5 t (1 - t)
    |t - 1/2|``: ``(-Delta u* + u*)_ac = -a''_ac psi + a (psi - psi'')`` with
    ``a''_ac(t) = -pi^2 sin(pi t) - 2/5 sign(t - 1/2) (3 - 6 t)``, the second
    derivative away from the kink.  ``a'`` jumps by ``-1/5`` at ``t = 1/2``,
    so the dropped Dirac is ``(1/5) psi`` on ``Gamma`` -- times ``alpha``,
    exactly the line part of ``nu``.
    """
    x1, x2 = x[:, 0], x[:, 1]
    s = np.sign(x1 - 0.5)
    amp = np.sin(_PI * x1) - 0.4 * x1 * (1 - x1) * np.abs(x1 - 0.5)
    amp_dd = -(_PI ** 2) * np.sin(_PI * x1) - 0.4 * s * (3.0 - 6.0 * x1)
    ps = psi(x2)
    ps_dd = -(_PI ** 2) * (np.sin(_PI * x2) + 0.9 * np.sin(3 * _PI * x2))
    ac = -amp_dd * ps + amp * (ps - ps_dd)
    return state_exact(x) + alpha * ac - (x1 > 0.5).astype(np.float64)


def multiplier_load(nodes: NDArray, mass_lump: NDArray, h: float,
                    alpha: float) -> NDArray:
    """Return the exact P1 load of ``nu = 1_{Omega_R} dx + (alpha/5) psi dGamma``."""
    on_gamma = np.abs(nodes[:, 0] - 0.5) < 1e-12
    nu = mass_lump * (np.where(nodes[:, 0] > 0.5, 1.0, 0.0) + 0.5 * on_gamma)
    x2 = nodes[on_gamma, 1]

    def hat_load(k):        # int hat_j(t) sin(k pi t) dt on spacing h
        return 2 * (1 - np.cos(k * _PI * h)) / ((k * _PI) ** 2 * h) \
            * np.sin(k * _PI * x2)

    nu[on_gamma] += alpha * (hat_load(1) + hat_load(3) / 10) / 5
    return nu


# Dunavant degree-4 triangle quadrature (6 points, barycentric, weights
# normalized to the reference-triangle area), refined onto _SUBDIV^2 congruent
# subtriangles per element.  The analytic fields are trigonometric, so no
# polynomial rule integrates them exactly; the refinement keeps the quadrature
# error of the continuous-L2 columns far below the errors they measure.
_QW6 = np.array([0.109951743655322] * 3 + [0.223381589678011] * 3)
_QL6 = np.array([
    (0.816847572980459, 0.091576213509771, 0.091576213509771),
    (0.091576213509771, 0.816847572980459, 0.091576213509771),
    (0.091576213509771, 0.091576213509771, 0.816847572980459),
    (0.108103018168070, 0.445948490915965, 0.445948490915965),
    (0.445948490915965, 0.108103018168070, 0.445948490915965),
    (0.445948490915965, 0.445948490915965, 0.108103018168070),
])
_SUBDIV = 8


def _refined_rule(qw: NDArray, ql: NDArray, s: int) -> tuple[NDArray, NDArray]:
    """Map a barycentric rule onto the s^2 congruent subtriangles."""
    tris = []
    for i in range(s):
        for j in range(s - i):
            tris.append(((i, j), (i + 1, j), (i, j + 1)))
            if i + j <= s - 2:
                tris.append(((i + 1, j), (i + 1, j + 1), (i, j + 1)))
    qws, qls = [], []
    for tri in tris:
        t = np.array([[a / s, b / s, 1.0 - (a + b) / s] for a, b in tri])
        qls.append(ql @ t)
        qws.append(qw / (s * s))
    return np.concatenate(qws), np.vstack(qls)


_QW, _QL = _refined_rule(_QW6, _QL6, _SUBDIV)


def _make_l2cont(nodes: NDArray, elem: NDArray):
    """Return ``(full coeffs, exact_fn) -> ||I_h v - f||_{L^2}``, by quadrature."""
    v = nodes[elem]                                     # (n_el, 3, 2)
    e1 = v[:, 1] - v[:, 0]
    e2 = v[:, 2] - v[:, 0]
    area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])

    def l2cont(coeffs, exact_fn) -> float:
        c = np.asarray(coeffs, dtype=np.float64)[elem]  # (n_el, 3)
        acc = np.zeros(area.shape[0])
        for q in range(_QL.shape[0]):
            qx = np.einsum("k,ekd->ed", _QL[q], v)      # (n_el, 2)
            diff = c @ _QL[q] - exact_fn(qx)
            acc += _QW[q] * diff ** 2
        return float(np.sqrt(np.sum(area * acc)))

    return l2cont


# The loads use the same rule on _LOAD_SUBDIV^2 subtriangles.  A load error
# enters the discrete solution itself, not just a reported norm, so it must sit
# far below the discretization error being measured.
_LOAD_SUBDIV = 4
_QW_LOAD, _QL_LOAD = _refined_rule(_QW6, _QL6, _LOAD_SUBDIV)


def _make_load(nodes: NDArray, elem: NDArray):
    """Return ``fun -> (int fun phi_j dx)_j`` over all nodes, by element quadrature.

    ``fun`` may jump across ``Gamma = {x_1 = 1/2}``, which must therefore be a
    mesh line: every element then lies on one side of it and the rule
    integrates a function that is smooth on each.
    """
    v = nodes[elem]                                     # (n_el, 3, 2)
    x1 = v[:, :, 0]
    if np.any((x1.min(axis=1) < 0.5 - 1e-12) & (x1.max(axis=1) > 0.5 + 1e-12)):
        raise ValueError("an element straddles x_1 = 1/2; the loads of the "
                         "discontinuous data need the interface on a mesh line.")
    e1 = v[:, 1] - v[:, 0]
    e2 = v[:, 2] - v[:, 0]
    area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    n_node = nodes.shape[0]

    def load(fun) -> NDArray:
        local = np.zeros((elem.shape[0], 3))
        for q in range(_QL_LOAD.shape[0]):
            qx = np.einsum("k,ekd->ed", _QL_LOAD[q], v)  # (n_el, 2)
            local += (fun(qx) * (_QW_LOAD[q] * area))[:, None] \
                * _QL_LOAD[q][None, :]
        out = np.zeros(n_node)
        for i in range(3):
            out += np.bincount(elem[:, i], weights=local[:, i],
                               minlength=n_node)
        return out

    return load


# Active-set iterations allowed for the discrete reference, and the safety
# factor on the round-off of the multiplier density in its set test.
_REF_MAX_ITER = 50
_REF_ROUNDOFF = 8.0


def _discrete_optimum(stiff: Any, weight: NDArray, rhs: NDArray,
                      desired_load: NDArray, alpha: float,
                      active_init: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    r"""Return ``(y, u, p)``, the optimum of the discrete problem itself, to round-off.

    The discrete problem ``min 1/2 ||y - y_d||_W^2 + alpha/2 ||u||_W^2`` s.t.
    ``K y = W u + b``, ``y >= 0`` nodally (``W`` the lumped mass,
    ``W y_d = desired_load``) is what every regularized driver approaches as
    ``eps -> 0`` on a fixed mesh.  Its KKT system,
    ``nu = W (y - y_d) + K^T p``, ``u = p / alpha``, ``min(y, nu / W) = 0``,
    is solved by the primal--dual active-set method (semismooth Newton on that
    min-function), which terminates finitely on the exact active set.  Each
    iteration solves the sparse saddle system of the current inactive set
    ``I`` (``y = 0`` on ``A``)::

        [ W_II     (K^T)_I. ] [y_I]   [ (W y_d)_I ]
        [ K_.I    -W / alpha] [ p ] = [     b     ]

    and moves to ``A = {nu_j / W_jj > y_j}``, a test that is scale-free in
    ``h``.  Eliminating ``p`` instead would leave the reduced Hessian
    ``W + alpha K^T W^-1 K``, whose ``~h^-4`` condition number spoils the
    round-off accuracy of the control on fine meshes.  A node whose test value
    lies within the round-off of ``nu`` keeps its current set: at the free
    boundary the decision itself shrinks to that size on fine meshes, and
    without the guard the set flips on noise instead of terminating.  The
    seed ``active_init`` (the exact solution's active set) only shortens the
    iteration -- its fixed point is the unique optimum whatever the start --
    and a repeated set is reported as a failure, never smoothed over.
    """
    stiff_t = sp.csr_matrix(stiff.T)
    stiff_c = sp.csc_matrix(stiff)
    abs_t = abs(stiff_t)
    n = weight.size
    active = np.asarray(active_init, dtype=bool).copy()
    seen: set[bytes] = set()
    for _ in range(_REF_MAX_ITER):
        idx = np.flatnonzero(~active)
        kkt = sp.bmat([[sp.diags(weight[idx]), stiff_t[idx]],
                       [stiff_c[:, idx], sp.diags(-weight / alpha)]],
                      format="csc")
        sol = spla.splu(kkt).solve(np.concatenate([desired_load[idx], rhs]))
        y = np.zeros(n)
        y[idx] = sol[:idx.size]
        p = sol[idx.size:]
        nu = weight * y - desired_load + stiff_t @ p
        score = nu / weight - y
        noise = _REF_ROUNDOFF * np.finfo(np.float64).eps * (
            weight * np.abs(y) + np.abs(desired_load)
            + abs_t @ np.abs(p)) / weight
        new = np.where(np.abs(score) <= noise, active, score > 0.0)
        if np.array_equal(new, active):
            return y, p / alpha, p
        key = new.tobytes()
        if key in seen:
            raise RuntimeError("scd1 discrete reference: the active-set "
                               "iteration cycles.")
        seen.add(key)
        active = new
    raise RuntimeError("scd1 discrete reference: the active-set iteration "
                       f"did not terminate in {_REF_MAX_ITER} steps.")


def discrete_multiplier_profile(level: int, alpha: float,
                                x2: float = 0.5) -> dict[str, list[float]]:
    """Return the discrete optimum's multiplier density along the cut ``x_2 = x2``.

    The optimum of the problem :func:`build_case` hands the drivers -- same
    mesh, operator, lumped masses and P1 loads of the continuous ``f`` and
    ``y_d`` -- solved by :func:`_discrete_optimum`.  Its multiplier
    ``nu = W (y - y_d) + K^T p`` is the nodal-load covector every driver's
    multiplier approaches on that mesh.  The profile has the format of a run's
    stored ``multiplier_profile``: the cut's free nodes sorted by ``x_1`` and
    the nodal density ``nu_j / m_j``.
    """
    fem = build_dirichlet(level)
    nodes = fem.free_coords
    mass_lump = fem.m_x
    row = np.abs(nodes[:, 1] - x2) < 1e-12
    if not np.any(row):
        raise ValueError(f"x_2 = {x2} is not a mesh line at level {level}.")
    load = _make_load(fem.nodes_all, fem.elem)
    rhs = load(source_exact)[fem.free_dof]
    desired_load = load(lambda x: desired_exact(x, alpha))[fem.free_dof]
    y, _, p = _discrete_optimum(fem.reaction_diffusion, mass_lump, rhs,
                                desired_load, alpha,
                                active_init=nodes[:, 0] > 0.5 - 1e-12)
    nu = mass_lump * y - desired_load + fem.reaction_diffusion.T @ p
    order = np.argsort(nodes[row, 0])
    return {"x1": nodes[row, 0][order].tolist(),
            "density": (nu[row] / mass_lump[row])[order].tolist()}


def build_case(run_cfg: dict[str, Any]) -> StateConstrainedCase:
    cfg = SCD1Config(
        discret_level=int(run_cfg.get("discret_level", 7)),
        alpha=float(run_cfg.get("alpha", 1.0)),
        discrete_reference=bool(run_cfg.get("discrete_reference", False)),
    )
    fem = build_dirichlet(cfg.discret_level)
    nodes = fem.free_coords
    n = fem.n_space
    h = 2.0 ** -cfg.discret_level
    mass_lump = fem.m_x
    mass = fem.M_x
    a = cfg.alpha

    # Nodal values of the analytic solution and the P1 load of its multiplier
    # (references of the interpolant errors and the multiplier diagnostics).
    y_star = state_exact(nodes)
    u_star = control_exact(nodes)
    p_star = a * u_star
    nu = multiplier_load(nodes, mass_lump, h, a)
    # The continuous data, discretized as P1 loads (module docstring).
    load = _make_load(fem.nodes_all, fem.elem)
    free = fem.free_dof
    rhs = load(source_exact)[free]
    desired_load = load(lambda x: desired_exact(x, a))[free]
    desired = desired_load / mass_lump
    # The discrete optimum, solved up front so that a failure aborts the run
    # before its solve; its cost is part of t_setup_s.  The exact active set,
    # the closure of Omega_R, seeds the active-set iteration.
    ref = None
    if cfg.discrete_reference:
        ref = _discrete_optimum(fem.reaction_diffusion, mass_lump, rhs,
                                desired_load, a,
                                active_init=nodes[:, 0] > 0.5 - 1e-12)

    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass, desired, mass_lump)],
        control_terms=[ControlQuadTerm(a, mass, mass_lump)],
    )
    state_constraint = StateConstraint(np.zeros(n), np.full(n, np.inf))

    common = dict(
        num_state_dof=n, lhs_mat=fem.reaction_diffusion, control_ops=[mass],
        rhs_vec=rhs,
        state_lump_diag=mass_lump, control_lump_diags=[mass_lump],
        control_mass_mat=[mass],
    )

    def pde_builder(family: str):
        if family == "cholmod":
            return PDELinear(**common, default_solver="cholmod")
        return PDELinear(**common, precond=fem.multigrid())

    # Errors against the solution of the continuous problem, in two forms.
    # ``err_*_L2cont_*`` integrates the P1 function against the analytic field
    # itself (refined quadrature): the distance to the continuous optimum, and
    # the error the report tabulates.  ``err_*_{L2,H1,Linf}_*`` compare the
    # coefficient vectors with the nodal interpolant of the analytic solution
    # (consistent-mass L2, full H1, nodal max), so they leave out the
    # interpolation error.
    # All exact fields vanish on the boundary, so the zero-padded free-DOF
    # coefficients are the full nodal interpolants.  With ``discrete_reference``
    # the same three norms are also taken against the discrete optimum
    # (``err_*_{L2,H1,Linf}disc_*``): with no discretization error in them,
    # they isolate what regularization and solver add on a fixed mesh.
    l2cont = _make_l2cont(fem.nodes_all, fem.elem)
    n_all = fem.nodes_all.shape[0]

    def _padded(coeffs: NDArray) -> NDArray:
        full = np.zeros(n_all)
        full[fem.free_dof] = np.asarray(coeffs, dtype=np.float64).reshape(-1)
        return full

    p_exact_fn = lambda x: a * control_exact(x)         # noqa: E731
    cont_refs = {
        "y": l2cont(np.zeros(n_all), state_exact),
        "u": l2cont(np.zeros(n_all), control_exact),
        "p": l2cont(np.zeros(n_all), p_exact_fn),
    }

    def errors_fn(y_h, u_h, p_h):
        out: dict[str, float] = {}
        out.update(field_errors("y", y_h, y_star, fem.M_cons, fem.K_x))
        out.update(field_errors("u", u_h, u_star, fem.M_cons, fem.K_x))
        out.update(field_errors("p", p_h, p_star, fem.M_cons, fem.K_x))
        for name, vec, fn in (("y", y_h, state_exact),
                              ("u", u_h, control_exact), ("p", p_h, p_exact_fn)):
            abs_err = l2cont(_padded(vec), fn)
            out[f"err_{name}_L2cont_abs"] = abs_err
            out[f"err_{name}_L2cont_rel"] = abs_err / cont_refs[name]
        if ref is not None:
            for name, vec, opt in zip("yup", (y_h, u_h, p_h), ref):
                errs = field_errors(name, vec, opt, fem.M_cons, fem.K_x)
                for norm in ("L2", "H1", "Linf"):
                    for kind in ("abs", "rel"):
                        out[f"err_{name}_{norm}disc_{kind}"] = \
                            errs[f"err_{name}_{norm}_{kind}"]
        return out

    # Per-iteration trace errors: the same relative continuous-L2 errors, by
    # expanding
    #     ||v_h - v*||^2 = v^T M v - 2 v^T b + ||v*||^2,   b = (int v* phi_j)_j,
    # with M the consistent mass (v_h vanishes on the boundary, so the
    # free-DOF blocks suffice): one Gram mat-vec and two dot products per
    # field.  The expansion loses ~ eps_mach / rel_err^2 relative to
    # cancellation, far below plotting precision since a continuous-L2 error
    # never drops under the mesh's finite-element error.  The loads are built
    # on first use; p* = alpha u* reuses u*'s.
    trace_refs: dict[str, tuple[NDArray, float]] = {}

    def trace_errors_fn(y_h, u_h, p_h):
        if not trace_refs:
            b_u = load(control_exact)[free]
            trace_refs.update(
                y=(load(state_exact)[free], cont_refs["y"]),
                u=(b_u, cont_refs["u"]),
                p=(a * b_u, cont_refs["p"]),
            )

        def rel(approx, field):
            b, ref = trace_refs[field]
            if ref <= 0.0:
                return float("nan")
            v = np.asarray(approx, dtype=np.float64).reshape(-1)
            sq = float(v @ (fem.M_cons @ v)) - 2.0 * float(v @ b) + ref * ref
            return float(np.sqrt(max(sq, 0.0))) / ref

        return rel(u_h, "u"), rel(y_h, "y"), rel(p_h, "p")

    # Multiplier-measure diagnostics: density 1 on Omega_R plus the line
    # measure alpha psi/5 on Gamma (mass 31 alpha / (75 pi) ~ 0.1316 alpha)
    # sitting on top of the interface half-lumps of the volume part.
    interface = np.abs(nodes[:, 0] - 0.5) < 1e-12
    omega_r = nodes[:, 0] > 0.5 + 1e-12
    # Profile cut: a mesh line at every level, and where psi attains its
    # maximum, so the line load is sampled where it is largest.
    PROFILE_X2 = 0.5
    row = np.abs(nodes[:, 1] - PROFILE_X2) < 1e-12

    def extra_diagnostics(y_h, u_h, p_h, measure: Optional[NDArray]):
        if measure is None:
            return {}, None
        cols = {
            "mu_density_omega_r": float(
                np.mean(measure[omega_r] / mass_lump[omega_r])),
            "mu_mass_gamma": float(
                np.sum(measure[interface] - 0.5 * mass_lump[interface])),
            "mu_mass_total": float(np.sum(measure[interface | omega_r])),
        }
        order = np.argsort(nodes[row, 0])
        profile = {
            "x1": nodes[row, 0][order].tolist(),
            "density": (measure[row] / mass_lump[row])[order].tolist(),
            # The density of the exact multiplier's P1 load at the profile's
            # interface node (half-lump of the volume part + the psi line
            # load).
            "gamma_density_exact": float(
                nu[interface & row][0] / mass_lump[interface & row][0]),
        }
        return cols, profile

    meta = {
        "problem_name": "scd1", "backend": "native",
        "discret_level": cfg.discret_level,
        "n_dof_state": n, "n_dof_control": n,
        "n_t": 0, "dim": 2, "t_final": 0.0, "alpha": a,
        "state_bound": "", "h": h, "tau": 0.0,
    }
    return StateConstrainedCase(
        name="scd1", objective=objective,
        state_constraint=state_constraint, meta=meta,
        _pde_builder=pde_builder,
        y_star=y_star, u_star=u_star, p_star=p_star, errors_fn=errors_fn,
        trace_errors_fn=trace_errors_fn,
        penalty_weights=None,           # drivers' "state_lump" = mass_lump
        extra_diagnostics_fn=extra_diagnostics,
        spatial=fem,
    )
