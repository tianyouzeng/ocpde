"""Elliptic distributed control with a lower state bound.

    min  1/2 ||y - y_d||^2_L2 + alpha/2 ||u||^2_L2
    s.t. -Delta y + y = u + f  on (0,1)^2,  y = 0 on the boundary,
         y >= 0,

with alpha = 1e-2 and the exact solution::

    y* = [sin(pi x_1) + sin(3 pi x_1)] sin(pi x_2)   on x_1 < 1/2,  0 elsewhere,
    u* = [sin(pi x_1) - 2/5 x_1 (1 - x_1) |x_1 - 1/2|] psi(x_2),
    p* = alpha u*,
    psi(x_2) = sin(pi x_2) + sin(3 pi x_2) / 10,
    <nu, v> = int_{Omega_R} v dx + alpha/5 int_Gamma psi v ds,

where Omega_R = {x_1 > 1/2} and Gamma = {x_1 = 1/2}.  The discrete source b_h
and target y_dh are built from the nodal interpolants y*_h, u*_h, p*_h and the
load vector nu_h of nu, with A the stiffness matrix, M the lumped mass and
K = A + M::

    b_h = K y*_h - M u*_h,      M y_dh = M y*_h + K^T p*_h - nu_h.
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
from ocpde.preconditioners.multigrid import TriangleP1ChebyshevMultigrid
from ocpde.problems import (
    ControlQuadTerm,
    OCProblem,
    PDELinear,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.moreau_yosida import MoreauYosida


ALPHA = 0.01
LEVEL = 7
EPS_PATH = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9)
RTOL = 1e-5
GMRES_SIGMA = 1e-10
N_VCYCLES = 2
CHEBY_DEGREE = 10
PI = np.pi


def psi(x2):
    return np.sin(PI * x2) + np.sin(3 * PI * x2) / 10


def state_exact(x):
    left = (np.sin(PI * x[:, 0]) + np.sin(3 * PI * x[:, 0])) * np.sin(PI * x[:, 1])
    return np.where(x[:, 0] < 0.5, left, 0.0)


def control_exact(x):
    """Return ``u*``; in the library's sign convention ``p* = ALPHA u*``."""
    x1 = x[:, 0]
    return (np.sin(PI * x1) - 0.4 * x1 * (1 - x1) * np.abs(x1 - 0.5)) * psi(x[:, 1])


def multiplier_covector(nodes, mass_lump, h, alpha):
    """Return the exact P1 load of ``nu = 1_{Omega_R} dx + (alpha/5) psi dGamma``."""
    on_gamma = np.abs(nodes[:, 0] - 0.5) < 1e-12
    nu = mass_lump * (np.where(nodes[:, 0] > 0.5, 1.0, 0.0) + 0.5 * on_gamma)
    x2 = nodes[on_gamma, 1]

    def hat_load(k):        # int hat_j(t) sin(k pi t) dt on spacing h
        return 2 * (1 - np.cos(k * PI * h)) / ((k * PI) ** 2 * h) * np.sin(k * PI * x2)

    nu[on_gamma] += alpha * (hat_load(1) + hat_load(3) / 10) / 5
    return nu


def main() -> None:
    print(f"[setup] SCD1 elliptic MY--SSN: level={LEVEL}, alpha={ALPHA:g}",
          flush=True)
    fem = UnitSquareTriMeshP1(discret_level=LEVEL)
    nodes = fem.node[fem.free_dof, :]
    n = fem.num_free_dof
    h = 2.0 ** -LEVEL
    mass_lump = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    mass = sp.diags(mass_lump).tocsr()
    state_op = sp.csr_matrix(fem.stiffness_free()) + mass

    y_star = state_exact(nodes)
    u_star = control_exact(nodes)
    p_star = ALPHA * u_star
    nu = multiplier_covector(nodes, mass_lump, h, ALPHA)
    # Manufactured data: the analytic quadruple is the exact discrete KKT point.
    rhs = state_op @ y_star - mass_lump * u_star
    desired = y_star + (state_op.T @ p_star - nu) / mass_lump

    multigrid = TriangleP1ChebyshevMultigrid(
        fem.mesh_list,
        fem.fe_space_list,
        cheby_degree=CHEBY_DEGREE,
        n_cycles=N_VCYCLES,
    )
    multigrid.construct_res_list()

    pde = PDELinear(
        num_state_dof=n,
        lhs_mat=state_op,
        control_ops=[mass],
        rhs_vec=rhs,
        state_lump_diag=mass_lump,
        control_lump_diags=[mass_lump],
        control_mass_mat=[mass],
        precond=multigrid,
    )
    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass, desired, mass_lump)],
        control_terms=[ControlQuadTerm(ALPHA, mass, mass_lump)],
    )
    problem = OCProblem(
        pde=pde,
        obj=objective,
        state_constraint=StateConstraint(np.zeros(n), np.full(n, np.inf)),
    )
    print(f"[setup] state dof={n}, J at the analytic optimum="
          f"{objective.obj(y_star, u_star):.6f}", flush=True)

    driver = MoreauYosida(
        problem,
        EPS_PATH,
        max_iter=len(EPS_PATH),
        rtol=RTOL,
        atol=0,
        kkt_residual_mode="hilbert",
        verbose=True,
        subproblem_solver_opts={"rtol": 1e-6, "atol": 0,
                                "gmres_sigma": GMRES_SIGMA},
        stop_criterion="kkt",
    )
    start = timer()
    driver.solve()
    elapsed = timer() - start

    state, control, adjoint = driver.y_opt, driver.u_opt, driver.p_opt
    total_newton = sum(rec.num_newton_iters for rec in driver.history)
    # max(mu) is the multiplier density eps^{-1} (y_c - y)_+; the nodal density
    # of nu on Gamma is 1/2 + ALPHA psi(x_2)/(5h), the half from the volume part.
    print(f"\n      eps  Newton     |A-|   viol_inf     max(mu)      J_base"
          f"        (mu on Gamma -> {0.5 + 0.9 * ALPHA / (5.0 * h):.1f})")
    for rec in driver.history:
        print(
            f"  {rec.epsilon:.1e}  {rec.num_newton_iters:6d}  "
            f"{rec.n_active_lower:6d} {rec.violation_linf:11.3e} "
            f"{rec.multiplier_lower_max:11.3e} {rec.j_base:11.6e}"
        )

    pde_residual = (pde.lhs_mat @ state - pde.control_ops[0] @ control
                    - pde.rhs_vec)

    def rel_err(computed, exact):
        """Return the relative error in the discrete L2 (lumped-mass) norm."""
        return float(np.sqrt(mass_lump @ (computed - exact) ** 2)
                     / np.sqrt(mass_lump @ exact ** 2))

    print(
        f"\n[result] converged={driver.converged}, "
        f"eps stages={len(driver.history)}, "
        f"Newton iterations={total_newton}, wall={elapsed:.2f}s, "
        f"relative KKT={driver.relative_residual:.3e}"
    )
    print(
        f"         ||Ky-Mu-f||_inf={np.linalg.norm(pde_residual, np.inf):.3e}, "
        f"max(y_c-y)={np.max(-state):.3e}, "
        f"factor applies/Newton="
        f"{multigrid.num_solve_calls / max(total_newton, 1):.1f}"
    )
    print(
        f"[error]  rel y={rel_err(state, y_star):.4e}  "
        f"rel u={rel_err(control, u_star):.4e}  "
        f"rel p={rel_err(adjoint, p_star):.4e}"
    )
    # The multiplier measure mu = -(penalty gradient): density 1 on Omega_R,
    # plus the line measure alpha psi/5 on Gamma over the interface half-lumps.
    assert driver.regularized_problem is not None
    measure = -driver.regularized_problem.obj.multiplier_covector(state)
    on_gamma = np.abs(nodes[:, 0] - 0.5) < 1e-12
    omega_r = nodes[:, 0] > 0.5 + 1e-12
    density = np.mean(measure[omega_r] / mass_lump[omega_r])
    line_mass = np.sum(measure[on_gamma] - 0.5 * mass_lump[on_gamma])
    print(
        f"[mu]     density on Omega_R={density:.4f} (exact 1), "
        f"line mass on Gamma={line_mass:.4f} "
        f"(exact {ALPHA * 31 / (75 * PI):.4f}), "
        f"rel TV err={np.sum(np.abs(measure - nu)) / np.sum(np.abs(nu)):.3e}",
        flush=True,
    )
    if not driver.converged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
