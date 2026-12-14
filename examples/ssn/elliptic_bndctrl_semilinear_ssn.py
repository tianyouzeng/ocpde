"""Semilinear elliptic boundary control with a control box.

    min  J(y, u) = 1/2 ||y - y_Omega||_{L2(Omega)}^2 + mu/2 ||u||_{L2(Gamma)}^2
                   + int_Gamma e_u u ds + int_Gamma e_y y ds
    s.t. -Delta y + c(x) y = e_1       in  Omega = (0, 1)^2,
         d_nu y + y + y|y| = e_2 + u   on  Gamma,
              0 <= u <= 1              on  Gamma,

with mu = 1, c = x_2^2 + x_1 x_2, e_y = -3 - 2 x_1^2 - 2 x_1 x_2,
y_Omega = 1 + (x_1 + x_2)^2, e_1 = -2 + (1 + x_1^2 + x_1 x_2)(x_2^2 + x_1 x_2),
q(t) = 8 (t - 1/2)^2 + 1/2, r(t) = 1 - 16 t (t - 1/4)(t - 3/4)(t - 1) and, on the
sides Gamma_1..Gamma_4 (bottom/right/top/left)::

    e_u = [1 - x_1^3 | 1 - min{q(x_2), r(x_2)} | 1 - x_1^2 | 1 + x_2 (1 - x_2)],
    e_2 = [2 - x_1 + 3 x_1^2 - x_1^3 + x_1^4 | 8 + 6 x_2 + x_2^2 - min{q(x_2), 1} |
           2 + 4 x_1 + 3 x_1^2 + 2 x_1^3 + x_1^4 | 2 - x_2],

and the exact solution::

    y*(x) = 1 + x_1^2 + x_1 x_2,   p*(x) = 1,
    u*    = [x_1^3 | min{q(x_2), 1} | x_1^2 | 0]  on Gamma_1..Gamma_4.
"""

import importlib.util
import sys
from pathlib import Path
from timeit import default_timer as timer

_REPO_ROOT = Path(__file__).resolve().parents[2]
if importlib.util.find_spec("ocpde") is None:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np
import scipy.sparse as sp

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.problems import (
    OCProblem, PDENonlinear, ControlConstraint,
    Objective,
)
from ocpde.solvers.ssn_nonlinear import SSNNonlinear


MU = 1.0                     # control cost weight
LOWER, UPPER = 0.0, 1.0
LEVELS = (4, 5, 6, 7)        # h = 2^-level


# ----------------------------------------------------------------------
# Problem data; x is an (n, 2) array of points.
# ----------------------------------------------------------------------
def c_coeff(x):
    return x[:, 1] ** 2 + x[:, 0] * x[:, 1]


def e_1(x):
    return -2.0 + (1.0 + x[:, 0] ** 2 + x[:, 0] * x[:, 1]) * c_coeff(x)


def e_y(x):
    return -3.0 - 2.0 * x[:, 0] ** 2 - 2.0 * x[:, 0] * x[:, 1]


def y_omega(x):
    return 1.0 + (x[:, 0] + x[:, 1]) ** 2


def y_star(x):
    return 1.0 + x[:, 0] ** 2 + x[:, 0] * x[:, 1]


def _parab(t):
    """Return q(t) = 8 (t - 1/2)^2 + 1/2, the first min{} branch on Gamma_2."""
    return 8.0 * (t - 0.5) ** 2 + 0.5


def e_u_side(s, x):
    x1, x2 = x[:, 0], x[:, 1]
    if s == 0:
        return 1.0 - x1 ** 3
    if s == 1:
        quart = 1.0 - 16.0 * x2 * (x2 - 0.25) * (x2 - 0.75) * (x2 - 1.0)
        return 1.0 - np.minimum(_parab(x2), quart)
    if s == 2:
        return 1.0 - x1 ** 2
    return 1.0 + x2 * (1.0 - x2)


def e_2_side(s, x):
    x1, x2 = x[:, 0], x[:, 1]
    if s == 0:
        return 2.0 - x1 + 3.0 * x1 ** 2 - x1 ** 3 + x1 ** 4
    if s == 1:
        return 8.0 + 6.0 * x2 + x2 ** 2 - np.minimum(_parab(x2), 1.0)
    if s == 2:
        return 2.0 + 4.0 * x1 + 3.0 * x1 ** 2 + 2.0 * x1 ** 3 + x1 ** 4
    return 2.0 - x2


def u_star_side(s, x):
    x1, x2 = x[:, 0], x[:, 1]
    if s == 0:
        return x1 ** 3
    if s == 1:
        return np.minimum(_parab(x2), 1.0)
    if s == 2:
        return x1 ** 2
    return np.zeros_like(x2)


# ----------------------------------------------------------------------
# Boundary (trace) assembly
# ----------------------------------------------------------------------
_GAUSS_XI = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
_GAUSS_W = np.array([5.0, 8.0, 5.0]) / 9.0


def boundary_sides(node, tol=1e-12):
    """Return the node indices of Gamma_1..Gamma_4, each sorted along its side."""
    sides = []
    for s in range(4):
        if s == 0:
            mask, coord = node[:, 1] < tol, node[:, 0]
        elif s == 1:
            mask, coord = node[:, 0] > 1.0 - tol, node[:, 1]
        elif s == 2:
            mask, coord = node[:, 1] > 1.0 - tol, node[:, 0]
        else:
            mask, coord = node[:, 0] < tol, node[:, 1]
        idx = np.where(mask)[0]
        sides.append(idx[np.argsort(coord[idx])])
    return sides


def _side_coord(s, node_side):
    return node_side[:, 1] if s in (1, 3) else node_side[:, 0]


def _side_points(s, t):
    zeros, ones = np.zeros_like(t), np.ones_like(t)
    if s == 0:
        return np.column_stack([t, zeros])
    if s == 1:
        return np.column_stack([ones, t])
    if s == 2:
        return np.column_stack([t, ones])
    return np.column_stack([zeros, t])


def trace_mass_matrix(node, sides):
    """Return the consistent P1 boundary mass ``int_Gamma phi_i phi_j ds`` (N x N)."""
    N = node.shape[0]
    rows, cols, vals = [], [], []
    for s, idx in enumerate(sides):
        t = _side_coord(s, node[idx])
        h = np.diff(t)
        a, b = idx[:-1], idx[1:]
        rows += [a, b, a, b]
        cols += [a, b, b, a]
        vals += [h / 3.0, h / 3.0, h / 6.0, h / 6.0]
    coo = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(N, N))
    return coo.tocsr()


def trace_load_vector(node, sides, func_side):
    """Return the boundary load ``int_Gamma f phi_i ds`` for f = ``func_side(s, x)``."""
    N = node.shape[0]
    load = np.zeros(N)
    for s, idx in enumerate(sides):
        t = _side_coord(s, node[idx])
        t_a, t_b = t[:-1], t[1:]
        h = t_b - t_a
        for xi_ref, w_ref in zip(_GAUSS_XI, _GAUSS_W):
            xi = 0.5 * (t_a + t_b) + 0.5 * h * xi_ref
            w_q = 0.5 * h * w_ref
            vals = func_side(s, _side_points(s, xi))
            np.add.at(load, idx[:-1], w_q * vals * (t_b - xi) / h)
            np.add.at(load, idx[1:], w_q * vals * (xi - t_a) / h)
    return load


# ----------------------------------------------------------------------
# Single-level setup + solve
# ----------------------------------------------------------------------
def run(level, verbose=False):
    fem = UnitSquareTriMeshP1(discret_level=level)
    node = fem.node
    N = node.shape[0]

    # Domain matrices on all nodes (Robin problem: no Dirichlet elimination).
    K = sp.csr_matrix(fem.get_stiffness_matrix())
    C = sp.csr_matrix(fem.assembler.get_reaction_matrix(c_coeff))
    M = sp.csr_matrix(fem.get_mass_matrix())
    m_full = np.asarray(M.sum(axis=1)).reshape(-1)
    b_e1 = np.asarray(fem.get_rhs_vec(e_1)).reshape(-1)

    # Boundary structures.
    sides = boundary_sides(node)
    M_gam = trace_mass_matrix(node, sides)
    w_full = np.asarray(M_gam.sum(axis=1)).reshape(-1)   # lumped trace mass
    b_e2 = trace_load_vector(node, sides, e_2_side)
    b_eu = trace_load_vector(node, sides, e_u_side)
    b_ey = trace_load_vector(node, sides, lambda s, x: e_y(x))

    bnd = np.unique(np.concatenate(sides))
    N_b = bnd.shape[0]
    M_u = M_gam.tocsc()[:, bnd].tocsr()                  # (N, N_b) coupling
    R_cons = M_gam[bnd, :].tocsc()[:, bnd].tocsr()       # (N_b, N_b) trace Gram
    w_b = w_full[bnd]
    b_eu_b = b_eu[bnd]

    # State equation: (K + C + M_gam) y + w|y|y - M_u u - b_e1 - b_e2 = 0,
    # with the lumped-trace nonlinearity N(y)_i = w_i y_i |y_i|.
    K_lin = (K + C + M_gam).tocsr()
    neg_M_u = (-M_u).tocsr()
    pde = PDENonlinear(
        num_state_dof=N,
        residual=lambda y, u: (K_lin @ y + w_full * (y * np.abs(y))
                               - M_u @ u - b_e1 - b_e2),
        jac_state=lambda y, u: (K_lin + sp.diags(2.0 * w_full * np.abs(y))).tocsr(),
        jac_control=lambda y, u: [neg_M_u],
        control_block_sizes=[N_b],
        state_lump_diag=m_full,
        control_lump_diags=[w_b],
        # Multiplier coupling: lumped trace mass; the objective uses R_cons.
        control_mass_mat=[sp.diags(w_b).tocsr()],
        hess_state_state=lambda y, u, p: sp.diags(
            2.0 * np.sign(y) * w_full * p).tocsr(),
        hess_state_state_lump=lambda y, u, p: 2.0 * np.sign(y) * w_full * p,
        default_solver="direct")

    # Objective with linear terms:  1/2 ||y - y_Omega||_M^2 + b_ey^T y
    #                             + mu/2 u^T R_cons u + b_eu^T u.
    y_om = y_omega(node)
    M_yom = np.asarray(M @ y_om).reshape(-1)
    H_uu = (MU * R_cons).tocsr()
    zero_yu = sp.csr_matrix((N, N_b))

    def _obj(y, u):
        d = y - y_om
        return (0.5 * float(d @ (M @ d)) + float(b_ey @ y)
                + 0.5 * float(u @ (H_uu @ u)) + float(b_eu_b @ u))

    def _obj_hess_precond(y, u):
        inv_state = 1.0 / m_full
        inv_ctrl = 1.0 / (MU * w_b)

        def _solve(r):
            r_vec = np.asarray(r, dtype=np.float64).reshape(-1)
            return np.concatenate(
                [r_vec[:N] * inv_state, r_vec[N:] * inv_ctrl])
        return _solve

    objective = Objective(
        obj=_obj,
        obj_grad_state=lambda y, u: np.asarray(M @ y).reshape(-1) - M_yom + b_ey,
        obj_grad_control=lambda y, u: np.asarray(H_uu @ u).reshape(-1) + b_eu_b,
        obj_hess_state_state=lambda y, u: M,
        obj_hess_control_control=lambda y, u: H_uu,
        obj_hess_state_control=lambda y, u: zero_yu,
        is_obj_hess_const=True,
        is_obj_hess_block_diagonal=True,
        obj_hess_precond=_obj_hess_precond,
        obj_hess_state_state_lump=lambda y, u: m_full.copy(),
        obj_hess_control_control_lump=lambda y, u: MU * w_b)

    constraint = ControlConstraint(
        lower_bounds=[np.full((N_b,), LOWER)],
        upper_bounds=[np.full((N_b,), UPPER)])
    problem = OCProblem(pde=pde, obj=objective,
                        control_constraint=constraint)

    ssn = SSNNonlinear(
        problem=problem, prox_param=max(MU, 1e-2), atol=1e-8,
        gmres_sigma=1e-3, linear_solver="auto", clip_control=True,
        init_state_solve=True, max_iter=40, verbose=verbose)

    num_steps = 0
    orig_step = ssn.step

    def counting_step(w):
        nonlocal num_steps
        num_steps += 1
        return orig_step(w)

    ssn.step = counting_step

    t0 = timer()
    sol = ssn.solve()
    elapsed = timer() - t0

    y_h = sol[:N]
    u_h = sol[N:N + N_b]
    p_h = sol[N + N_b:2 * N + N_b]

    # Exact solution at the nodes (u* side-wise; corner values coincide).
    y_ex = y_star(node)
    u_ex_full = np.zeros(N)
    for s, idx in enumerate(sides):
        u_ex_full[idx] = u_star_side(s, node[idx])
    u_ex = u_ex_full[bnd]

    ey_h = y_h - y_ex
    eu_h = u_h - u_ex
    return {
        "level": level, "N": N, "N_b": N_b,
        "steps": num_steps, "time": elapsed,
        "solver": ssn.linear_solver,
        "y_L2": float(np.sqrt(ey_h @ (M @ ey_h))),
        "y_H1": float(np.sqrt(ey_h @ (K @ ey_h))),
        "u_L2G": float(np.sqrt(eu_h @ (R_cons @ eu_h))),
        "u_inf": float(np.linalg.norm(eu_h, np.inf)),
        "p_inf": float(np.linalg.norm(p_h - 1.0, np.inf)),
    }


def main() -> None:
    results = []
    for level in LEVELS:
        print(f"[solve] level {level} (h = 2^-{level}) ...", flush=True)
        res = run(level, verbose=(level == LEVELS[-1]))
        print(f"        N={res['N']}, N_b={res['N_b']}, "
              f"steps={res['steps']}, solver={res['solver']}, "
              f"time={res['time']:.2f}s", flush=True)
        results.append(res)

    def rate(key, i):
        if i == 0:
            return "  -- "
        r = np.log2(results[i - 1][key] / results[i][key])
        return f"{r:5.2f}"

    print("\n   h     ||y-y*||_L2 (rate)  |y-y*|_H1 (rate)  "
          "||u-u*||_L2(G) (rate)  ||u-u*||_inf (rate)  ||p-p*||_inf")
    for i, r in enumerate(results):
        print(f"  2^-{r['level']}   {r['y_L2']:.3e} ({rate('y_L2', i)})   "
              f"{r['y_H1']:.3e} ({rate('y_H1', i)})    "
              f"{r['u_L2G']:.3e} ({rate('u_L2G', i)})      "
              f"{r['u_inf']:.3e} ({rate('u_inf', i)})     "
              f"{r['p_inf']:.3e}")
    print("\n  paper Test 1 (piecewise-constant controls), h=2^-6: "
          "y_L2=1.98e-5, y_H1=8.78e-3, u_L2=1.09e-2, u_inf=3.06e-2")


if __name__ == "__main__":
    main()
