"""Elliptic distributed control on the unit disk with a lower state bound.

    min  1/2 ||y-y_d||^2_L2(Omega) + alpha/2 ||u||^2_L2(Omega)
    s.t. -Delta y = u              in Omega = B(0, 1),
         y = 0                     on boundary(Omega),
         y_a <= y                  in Omega.

With ``r=|x|`` and ``C=1/(2*pi*alpha)``, the data and the exact solution are

    y_d(r) = y*(r) = C [r^2/4 (-1 + log(r)) + 1/4],
    y_a(r)          = C [-r/2 + 1/4],
    u*(r)           = -C log(r),
    mu*             = delta_0.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from timeit import default_timer as timer

_REPO_ROOT = Path(__file__).resolve().parents[2]
if importlib.util.find_spec("ocpde") is None:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np
import ufl
from dolfinx import fem as dfem
from dolfinx import mesh as dmesh
from mpi4py import MPI

from ocpde.fem.utils.fenicsx import FenicsxLinearPDE
from ocpde.preconditioners.fenics_amg import HypreAMG
from ocpde.problems import (
    ControlQuadTerm,
    OCProblem,
    PDELinear,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.alm import ALM


ALPHA = float(os.environ.get("OCPDE_ALPHA", "1.0"))
FINE_H = float(os.environ.get("OCPDE_FINE_H", "0.025"))
ALM_RTOL = float(os.environ.get("OCPDE_ALM_RTOL", "1e-7"))
ALM_ATOL = float(os.environ.get("OCPDE_ALM_ATOL", "1e-12"))
ALM_MAX_ITER = int(os.environ.get("OCPDE_ALM_MAX_ITER", "16"))
SSN_ATOL = float(os.environ.get("OCPDE_SSN_ATOL", "1e-9"))
GMRES_SIGMA = float(os.environ.get("OCPDE_GMRES_SIGMA", "1e-3"))
QUADRATURE_DEGREE = int(os.environ.get("OCPDE_QUADRATURE_DEGREE", "10"))

_C = 1.0 / (2.0 * np.pi * ALPHA)


def _radius(x):
    return np.sqrt(x[0] ** 2 + x[1] ** 2)


def exact_state_expr(x):
    """Evaluate ``y*`` nodally, taking ``r^2 log(r) = 0`` at ``r=0``."""
    r = _radius(x)
    r2_log_r = np.zeros_like(r)
    nonzero = r > 0.0
    r2_log_r[nonzero] = r[nonzero] ** 2 * np.log(r[nonzero])
    return _C * (0.25 * r2_log_r - 0.25 * r**2 + 0.25)


def state_lower_expr(x):
    return _C * (-0.5 * _radius(x) + 0.25)


def bcs_factory(V):
    msh = V.mesh
    msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
    boundary_facets = dmesh.exterior_facet_indices(msh.topology)
    boundary_dofs = dfem.locate_dofs_topological(
        V, msh.topology.dim - 1, boundary_facets
    )
    return [dfem.dirichletbc(0.0, boundary_dofs, V)]


def a_form(y, v):
    return ufl.inner(ufl.grad(y), ufl.grad(v)) * ufl.dx


def b_form(u, v):
    return u * v * ufl.dx


def L_form(v, ctx):
    zero = dfem.Constant(ctx.mesh, 0.0)
    return zero * v * ufl.dx


def gmsh_disk_with_center(h: float):
    """Generate a unit-disk mesh with the origin embedded as a vertex."""
    if not np.isfinite(h) or h <= 0.0:
        raise ValueError(f"FINE_H must be finite and positive; got {h!r}.")

    import gmsh
    from dolfinx.io.gmsh import model_to_mesh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.model.add(f"singular_state_constraint_h{h:g}")
        surface = gmsh.model.occ.addDisk(
            0.0, 0.0, 0.0, 1.0, 1.0
        )
        center = gmsh.model.occ.addPoint(0.0, 0.0, 0.0, h)
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.embed(0, [center], 2, surface)
        gmsh.model.addPhysicalGroup(2, [surface], tag=1)
        gmsh.model.mesh.generate(2)
        mesh_data = model_to_mesh(
            gmsh.model, MPI.COMM_SELF, rank=0, gdim=2
        )
    finally:
        gmsh.finalize()
    return mesh_data.mesh


def _as_fem_function(pde_data, coefficients):
    function = dfem.Function(pde_data.V)
    function.x.array[:] = 0.0
    function.x.array[pde_data.free_dof] = np.asarray(
        coefficients, dtype=np.float64
    ).reshape(-1)
    function.x.scatter_forward()
    return function


def _assemble_l2_errors(pde_data, state, control):
    """Integrate errors without evaluating ``log(r)`` at the center node."""
    state_h = _as_fem_function(pde_data, state)
    control_h = _as_fem_function(pde_data, control)
    x = ufl.SpatialCoordinate(pde_data.mesh)
    r = ufl.sqrt(x[0] ** 2 + x[1] ** 2)
    state_exact = _C * (
        0.25 * r**2 * (ufl.ln(r) - 1.0) + 0.25
    )
    control_exact = -_C * ufl.ln(r)
    dx_q = ufl.Measure(
        "dx",
        domain=pde_data.mesh,
        metadata={"quadrature_degree": QUADRATURE_DEGREE},
    )
    state_error_sq = dfem.assemble_scalar(
        dfem.form((state_h - state_exact) ** 2 * dx_q)
    )
    control_error_sq = dfem.assemble_scalar(
        dfem.form((control_h - control_exact) ** 2 * dx_q)
    )
    return (
        float(np.sqrt(max(state_error_sq, 0.0))),
        float(np.sqrt(max(control_error_sq, 0.0))),
    )


def main() -> None:
    if not np.isfinite(ALPHA) or ALPHA <= 0.0:
        raise ValueError(
            f"OCPDE_ALPHA must be finite and positive; got {ALPHA!r}."
        )

    print(
        f"[setup] singular elliptic Example 2: alpha={ALPHA:g}, "
        f"target_h={FINE_H:g}",
        flush=True,
    )
    t0 = timer()
    fine_mesh = gmsh_disk_with_center(FINE_H)
    pde_data = FenicsxLinearPDE(
        element=("Lagrange", 1),
        a_form=a_form,
        b_form=b_form,
        L_form=L_form,
        bcs_factory=bcs_factory,
        mesh_list=[fine_mesh],
    )
    assembly_time = timer() - t0

    coordinates = pde_data.free_dof_coordinates
    radii = np.linalg.norm(coordinates, axis=1)
    center_index = int(np.argmin(radii))
    center_radius = float(radii[center_index])
    center_tolerance = 100.0 * np.finfo(float).eps
    if center_radius > center_tolerance:
        raise RuntimeError(
            "The gmsh disk does not contain the origin as a free P1 degree "
            f"of freedom (nearest radius {center_radius:.3e})."
        )

    stiffness = pde_data.K_free.tocsr()
    mass = pde_data.M_free.tocsr()
    mass_lump = np.asarray(
        pde_data.M_lump_free_diag, dtype=np.float64
    )
    rhs = pde_data.rhs_free
    n = pde_data.num_free_dof
    desired = pde_data.nodal_interpolation_free(exact_state_expr)
    state_lower = pde_data.nodal_interpolation_free(state_lower_expr)
    exact_gap = desired - state_lower
    data_tolerance = 1e3 * np.finfo(float).eps
    if np.min(exact_gap) < -data_tolerance:
        raise RuntimeError(
            "The manufactured exact state violates its lower bound."
        )
    if abs(exact_gap[center_index]) > data_tolerance:
        raise RuntimeError(
            "The manufactured exact state and lower bound do not contact "
            "at the embedded origin."
        )

    amg = HypreAMG(
        pc_hypre_boomeramg_strong_threshold=0.5,
        pc_hypre_boomeramg_coarsen_type="HMIS",
        pc_hypre_boomeramg_interp_type="ext+i",
    )
    objective = QuadObjective(
        state_terms=[
            StateQuadTerm(
                weight=1.0,
                mass_mat=mass,
                target_vec=desired,
                mass_lump_diag=mass_lump,
            )
        ],
        control_terms=[
            ControlQuadTerm(
                weight=ALPHA,
                mass_mat=mass,
                mass_lump_diag=mass_lump,
            )
        ],
    )
    pde = PDELinear(
        num_state_dof=n,
        lhs_mat=stiffness,
        control_ops=[mass],
        rhs_vec=rhs,
        state_lump_diag=mass_lump,
        control_lump_diags=[mass_lump],
        control_mass_mat=[mass],
        precond=amg,
        default_solver="iterative",
    )
    constraint = StateConstraint(
        state_lower, np.full(n, np.inf)
    )
    problem = OCProblem(
        pde=pde,
        obj=objective,
        state_constraint=constraint,
    )
    print(
        f"[setup] cells={fine_mesh.topology.index_map(2).size_local}, "
        f"free dof={n}, center dof={center_index}, "
        f"assembly={assembly_time:.2f}s",
        flush=True,
    )

    solver = ALM(
        problem,
        sigma="geometric",
        sigma_update_param={"init": 1.0, "growth": 10.0},
        max_iter=ALM_MAX_ITER,
        rtol=ALM_RTOL,
        atol=ALM_ATOL,
        verbose=True,
        record_history=True,
        subproblem_solver_opts={
            "max_iter": 50,
            "rtol": 0.0,
            "atol": SSN_ATOL,
            "verbose": True,
            "linear_solver": "gmres",
            "gmres_sigma": GMRES_SIGMA,
            "linear_max_iter": 1000,
        },
    )
    t0 = timer()
    iterate = solver.solve()
    solve_time = timer() - t0

    assert solver.history is not None
    records = solver.history.records
    print("\n  stage      sigma  Newton relPrimal   relfeas     relPD")
    for record in records:
        aux = record.aux
        print(
            f"  {record.iter + 1:5d}  {aux['sigma']:9.1e}  "
            f"{int(aux['num_subproblem_iters']):6d}  "
            f"{aux['primal_relative_residual']:9.2e} "
            f"{aux['feasibility_relative']:9.2e} "
            f"{aux['relative_residual']:9.2e}"
        )

    state = iterate[:n]
    control = iterate[n:2 * n]
    final = records[-1].aux
    state_error_l2, control_error_l2 = _assemble_l2_errors(
        pde_data, state, control
    )
    pde_residual = stiffness @ state - mass @ control - rhs
    multiplier = np.asarray(solver.state_multiplier_opt).reshape(-1)
    multiplier_covector = np.asarray(
        solver.state_multiplier_covector_opt
    ).reshape(-1)
    multiplier_measure_mass = -float(np.sum(multiplier_covector))
    center_measure_mass = -float(multiplier_covector[center_index])

    print(
        f"\n[result] converged={solver.converged}, "
        f"reason={solver.stop_reason}, ALM stages={len(records)}, "
        f"SSN iterations={solver.total_subproblem_iters}, wall={solve_time:.2f}s"
    )
    print(
        f"         ||Ky-Mu||_inf={np.linalg.norm(pde_residual, np.inf):.3e}, "
        f"relPD={final['relative_residual']:.3e}"
    )
    print(
        f"         ||y_h-y*||_L2={state_error_l2:.3e}, "
        f"||u_h-u*||_L2={control_error_l2:.3e}, "
        f"max(u_h)={np.max(control):.3e}"
    )
    print(
        f"         -sum(W lambda)={multiplier_measure_mass:.6e} "
        f"(exact measure mass 1), "
        f"center share={center_measure_mass:.6e}"
    )
    print(f"         lambda_center={multiplier[center_index]:.6e}", flush=True)

    if not solver.converged:
        raise SystemExit("ALM did not certify convergence.")


if __name__ == "__main__":
    main()
