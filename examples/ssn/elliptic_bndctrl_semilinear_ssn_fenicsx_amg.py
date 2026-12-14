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
import ufl
from dolfinx import fem as dfem
from dolfinx import mesh as dmesh
import dolfinx.fem.petsc as fpetsc
from mpi4py import MPI
from petsc4py import PETSc

from ocpde.fem.utils.fenicsx import FenicsxLinearPDE
from ocpde.preconditioners.base import Preconditioner
from ocpde.preconditioners.fenics_amg import HypreAMG
from ocpde.problems import (
    ControlConstraint,
    Objective,
    OCProblem,
    PDENonlinear,
)
from ocpde.solvers.ssn_nonlinear import SSNNonlinear


MU = 1.0                     # control cost weight
LOWER, UPPER = 0.0, 1.0
LEVELS = (5, 6, 7)           # h = 2^-level
_TOL = 1e-8


# ----------------------------------------------------------------------
# Problem data as UFL expressions
# ----------------------------------------------------------------------
def _side_select(x, f_bottom, f_right, f_top, f_left):
    """Return f_bottom, f_right, f_top or f_left according to the side x lies on."""
    return ufl.conditional(
        x[1] < _TOL, f_bottom,
        ufl.conditional(
            x[0] > 1.0 - _TOL, f_right,
            ufl.conditional(x[1] > 1.0 - _TOL, f_top, f_left)))


def c_ufl(x):
    return x[1] ** 2 + x[0] * x[1]


def e_1_ufl(x):
    return -2.0 + (1.0 + x[0] ** 2 + x[0] * x[1]) * c_ufl(x)


def e_y_ufl(x):
    return -3.0 - 2.0 * x[0] ** 2 - 2.0 * x[0] * x[1]


def _parab_ufl(t):
    return 8.0 * (t - 0.5) ** 2 + 0.5


def e_2_ufl(x):
    return _side_select(
        x,
        2.0 - x[0] + 3.0 * x[0] ** 2 - x[0] ** 3 + x[0] ** 4,
        8.0 + 6.0 * x[1] + x[1] ** 2 - ufl.min_value(_parab_ufl(x[1]), 1.0),
        2.0 + 4.0 * x[0] + 3.0 * x[0] ** 2 + 2.0 * x[0] ** 3 + x[0] ** 4,
        2.0 - x[1])


def e_u_ufl(x):
    quart = 1.0 - 16.0 * x[1] * (x[1] - 0.25) * (x[1] - 0.75) * (x[1] - 1.0)
    return _side_select(
        x,
        1.0 - x[0] ** 3,
        1.0 - ufl.min_value(_parab_ufl(x[1]), quart),
        1.0 - x[0] ** 2,
        1.0 + x[1] * (1.0 - x[1]))


# Exact solution (numpy; x with shape (gdim, n) in the FEniCSx convention).
def y_star_np(x):
    return 1.0 + x[0] ** 2 + x[0] * x[1]


def y_omega_np(x):
    return 1.0 + (x[0] + x[1]) ** 2


def u_star_np(xy):
    """Return u* at boundary points xy of shape (n_b, 2); corner values coincide."""
    x1, x2 = xy[:, 0], xy[:, 1]
    out = np.zeros(x1.shape[0])
    out[x1 < _TOL] = 0.0                                     # Gamma_4 (left)
    top = x2 > 1.0 - _TOL
    out[top] = x1[top] ** 2                                  # Gamma_3
    right = x1 > 1.0 - _TOL
    out[right] = np.minimum(8.0 * (x2[right] - 0.5) ** 2 + 0.5, 1.0)  # Gamma_2
    bottom = x2 < _TOL
    out[bottom] = x1[bottom] ** 3                            # Gamma_1
    return out


class JacobiScaledAMG(Preconditioner):
    """Apply ``D^-1/2 AMG(D^-1/2 A D^-1/2) D^-1/2`` with ``D = diag(A)``."""

    def __init__(self, **boomeramg_opts):
        self._amg = HypreAMG(**boomeramg_opts)
        self._d_isqrt = None

    def set_matrix(self, matrix, *args, **kwargs):
        A = sp.csr_matrix(matrix)
        self._d_isqrt = 1.0 / np.sqrt(A.diagonal())
        D_isqrt = sp.diags(self._d_isqrt)
        return self._amg.set_matrix((D_isqrt @ A @ D_isqrt).tocsr())

    def solve(self, rhs, *args, **kwargs):
        r = np.asarray(rhs, dtype=np.float64).reshape(-1)
        z = self._d_isqrt * self._amg.solve(self._d_isqrt * r).reshape(-1)
        return z.reshape(-1, 1)


def _scipy_csr_from_petsc(A) -> sp.csr_array:
    A.assemble()
    ai, aj, av = A.getValuesCSR()
    return sp.csr_array((av, aj, ai), shape=A.size)


def _assemble_load(form) -> np.ndarray:
    vec = fpetsc.assemble_vector(dfem.form(form))
    vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    return np.asarray(vec.array, dtype=np.float64).copy()


# ----------------------------------------------------------------------
# Single-level setup + solve
# ----------------------------------------------------------------------
def run(level, verbose=False):
    n = 2 ** level
    msh = dmesh.create_unit_square(
        MPI.COMM_SELF, n, n, cell_type=dmesh.CellType.triangle)
    x = ufl.SpatialCoordinate(msh)
    dsq = ufl.Measure("ds", domain=msh, metadata={"quadrature_degree": 6})

    # Linear part of the state operator and the constant load:
    #   K_lin = stiffness + reaction c(x) + Robin trace mass,
    #   rhs   = int e_1 v dx + int_Gamma e_2 v ds.
    pde_data = FenicsxLinearPDE(
        element=("Lagrange", 1),
        a_form=lambda y, v: (ufl.inner(ufl.grad(y), ufl.grad(v)) * ufl.dx
                             + c_ufl(x) * y * v * ufl.dx + y * v * ufl.ds),
        L_form=lambda v, ctx: e_1_ufl(x) * v * ufl.dx + e_2_ufl(x) * v * dsq,
        bcs_factory=lambda V: [],          # pure Robin: all DOFs free
        mesh_list=[msh],
    )
    N = pde_data.num_free_dof
    V = pde_data.V
    K_lin = pde_data.K_free.tocsr()
    M = pde_data.M_free.tocsr()            # consistent volume mass
    m_full = pde_data.M_lump_free_diag
    rhs = pde_data.rhs_free                # b_e1 + b_e2
    v_te = ufl.TestFunction(V)

    # Boundary structures.
    M_gam = _scipy_csr_from_petsc(fpetsc.assemble_matrix(
        dfem.form(ufl.TrialFunction(V) * v_te * ufl.ds)))
    msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
    bnd = np.sort(np.asarray(dfem.locate_dofs_topological(
        V, msh.topology.dim - 1, dmesh.exterior_facet_indices(msh.topology)),
        dtype=np.int64))
    N_b = int(bnd.size)
    M_u = (M_gam[:, bnd]).tocsr()                       # (N, N_b) coupling
    R_cons = (M_gam[bnd, :][:, bnd]).tocsr()            # (N_b, N_b) trace Gram
    w_full = np.asarray(M_gam.sum(axis=1)).reshape(-1)  # lumped trace mass
    w_b = w_full[bnd]

    # Objective linear-term loads int_Gamma e_u phi_i ds / int_Gamma e_y phi_i ds.
    b_eu_b = _assemble_load(e_u_ufl(x) * v_te * dsq)[bnd]
    b_ey = _assemble_load(e_y_ufl(x) * v_te * dsq)

    # State equation: K_lin y + w|y|y - M_u u - rhs = 0 (lumped-trace y|y|).
    amg = JacobiScaledAMG()
    neg_M_u = (-M_u).tocsr()
    pde = PDENonlinear(
        num_state_dof=N,
        residual=lambda y, u: (K_lin @ y + w_full * (y * np.abs(y))
                               - M_u @ u - rhs),
        jac_state=lambda y, u: (K_lin + sp.diags(2.0 * w_full * np.abs(y))).tocsr(),
        jac_control=lambda y, u: [neg_M_u],
        control_block_sizes=[N_b],
        state_lump_diag=m_full,
        control_lump_diags=[w_b],
        control_mass_mat=[sp.diags(w_b).tocsr()],
        hess_state_state=lambda y, u, p: sp.diags(
            2.0 * np.sign(y) * w_full * p).tocsr(),
        hess_state_state_lump=lambda y, u, p: 2.0 * np.sign(y) * w_full * p,
        linearized_state_precond=amg)

    # Objective with linear terms:  1/2 ||y - y_Omega||_M^2 + b_ey^T y
    #                             + mu/2 u^T R_cons u + b_eu^T u.
    y_om = pde_data.nodal_interpolation_free(y_omega_np)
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

    # Pure stiffness for the H1 seminorm (K_lin includes reaction and trace mass).
    K_grad = _scipy_csr_from_petsc(fpetsc.assemble_matrix(dfem.form(
        ufl.inner(ufl.grad(ufl.TrialFunction(V)), ufl.grad(v_te)) * ufl.dx)))
    y_ex = pde_data.nodal_interpolation_free(y_star_np)
    u_ex = u_star_np(pde_data.dof_coordinates[bnd, :])

    ey_h = y_h - y_ex
    eu_h = u_h - u_ex
    return {
        "level": level, "N": N, "N_b": N_b,
        "steps": num_steps, "time": elapsed,
        "solver": ssn.linear_solver,
        "y_L2": float(np.sqrt(ey_h @ (M @ ey_h))),
        "y_H1": float(np.sqrt(ey_h @ (K_grad @ ey_h))),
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
    print("\n  cf. in-repo-assembler demo (elliptic_bndctrl_semilinear_ssn.py), "
          "y_L2: 1.81e-4 / 4.47e-5 / 1.11e-5 at h=2^-5/-6/-7")


if __name__ == "__main__":
    main()
