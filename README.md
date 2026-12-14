# ocpde

**A solver library of classical methods for optimal control of PDEs.**

`ocpde` is a Python library of classical numerical methods for optimal control problems of PDEs, supporting control or state constraints.
It is the classical core of the [NumCoPDE Lab](https://github.com/tianyouzeng/NumCoPDE), and its
benchmark suites regenerate the classical numerical experiments of the accompanying review article.

## Features

- **Solvers** for unconstrained, control-constrained and state-constrained problems, covering
  reduced-space methods (GD, NCG, L-BFGS, CG), all-at-once Krylov and Newton methods (MINRES,
  Lagrange–Newton, semismooth Newton), operator splitting methods (inexact Uzawa, ADMM,
  primal-dual), and state-constraint solvers (Moreau–Yosida, Lavrentiev, augmented
  Lagrangian, ADMM).
- **Efficient implementation with structure-exploiting preconditioners**: geometric and algebraic multigrid, block-bidiagonal time sweeps, and variants adapted to nonlinear PDEs. User-defined preconditioners are supported.
- **Assembler-agnostic.** The library supports any discretization assembled into the `OCProblem` class format, whether by the built-in FEM toolbox, by FEniCSx/UFL (unstructured and Gmsh meshes), or by any other assembler.
- **Space-time front end.** Supports automatic assembly and preconditioner construction for some time-dependent problems, including linear and semilinear parabolic problems.
- **Extensible and observable**: supports customized preconditioners, parameter rules, and callbacks.
- **Reproducible benchmarks** for the review article's numerical experiments, and more than 100 self-verifying demo scripts. Also includes a shared module for solver-independent stopping conditions based on the KKT residual.

## Problem class

`ocpde` solves the optimal control problem

$$
\min_{y,u}\; J(y,u)
\quad\text{s.t.}\quad e(y,u)=0,\qquad u_a\le u\le u_b,\qquad y_a\le y\le y_b,
$$

with state $y$ and control $u$.
The state equation can be either affine (`PDELinear`) or of general nonlinear form with supplied Jacobians (`PDENonlinear`).
This includes elliptic and parabolic problems governed by diffusion, convection–diffusion, semilinear reaction–diffusion and bilinear state equations, with distributed or boundary control.
Multi-variable control is supported.

The library deals with the discretized version of the above problem, which can be automatically assembled by various mature tools like [FEniCSx](https://fenicsproject.org/). We also plan to implement an automation toolbox based on [UFL](https://fenics.readthedocs.io/projects/ufl/en/latest/manual/introduction.html) in the future.

## Solvers

All classes are importable from `ocpde.solvers`.

| Problem | Method | Linear PDE | Nonlinear PDE |
|---|---|---|---|
| Unconstrained | Gradient descent, nonlinear CG, L-BFGS | `GradientDescent`, `NCG`, `LBFGS` | same classes |
| | CG | `CG` | — |
| | MINRES | `MINRES` | — |
| | Lagrange–Newton | `NewtonLinear` | `NewtonNonlinear` |
| Control constrained | Semismooth Newton | `SSNLinear` | `SSNNonlinear` |
| | Inexact Uzawa | `InexactUzawaLinear` | `InexactUzawaNonlinear` |
| | ADMM | `ADMMLinear` | `ADMMNonlinear` |
| | Primal-dual | `CPLinear` | `CPNonlinear` |
| State constrained | Moreau–Yosida regularization | `MoreauYosida` | same class |
| | Lavrentiev regularization | `Lavrentiev` | same class |
| | ALM | `ALM` | same class |
| | ADMM | `ADMMSC` | same class |

## Installation

Clone the repository and add `src/` to the Python path.
Only NumPy and SciPy are required. Optional backends are detected at run time.

```bash
git clone https://github.com/tianyouzeng/ocpde.git
cd ocpde   # the repository root (contains src/, examples/, experiments/, tests/)

export PYTHONPATH=$PWD/src          # the experiment suites need PYTHONPATH=$PWD:$PWD/src
```

| Optional dependency | Used for |
|---|---|
| `dolfinx`, `ufl`, `petsc4py`, `mpi4py` | FEniCSx assembly bridge, `HypreAMG` (BoomerAMG) |
| `gmsh` | mesh generation for complex domains |
| `scikit-sparse` | CHOLMOD Cholesky / LDLᵀ factorizations |
| `scikit-umfpack` | UMFPACK sparse LU |
| `matplotlib` | figures of the benchmark suites |
| `pytest` | test suite |

Developed and tested with Python 3.12, NumPy 2.4, SciPy 1.17, DOLFINx 0.10 and Gmsh 4.15.

## Quick start

The script below solves the control-constrained elliptic problem

$$
\min_{y,u}\; \tfrac{1}{2}\lVert y-y_d\rVert_{L^2(\Omega)}^2 + \tfrac{\alpha}{2}\lVert u\rVert_{L^2(\Omega)}^2
\quad\text{s.t.}\quad -\Delta y = u+f \text{ in } \Omega,\qquad y=0 \text{ on } \partial\Omega,\qquad 0.3\le u\le 1,
$$

on the unit square $\Omega=(0,1)^2$ with $\alpha=10^{-3}$.
The script solves it at mesh size $h=2^{-7}$ by the semismooth Newton method with a multigrid-preconditioned Krylov method for the Newton systems:

```python
import numpy as np
import scipy.sparse as sp
from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import TriangleP1Multigrid
from ocpde.problems import (
    ControlConstraint, ControlQuadTerm, OCProblem, PDELinear,
    QuadObjective, StateQuadTerm)
from ocpde.solvers import SSNLinear

alpha = 1e-3
wave = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
y_d = lambda x: 5.0 * np.pi**2 * alpha * wave(x)
f = lambda x: 2.0 * np.pi**4 * alpha * wave(x) - np.clip(2.0 * wave(x), 0.3, 1.0)

# 1. Assemble: P1 operators on the unit square and a multigrid V-cycle.
fem = UnitSquareTriMeshP1(discret_level=7)
N = fem.num_free_dof
K = fem.stiffness_free(lambda x: np.eye(2))
m = np.asarray(fem.mass_lumped_free().diagonal())
M = sp.diags(m, format="csr")
mg = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
mg.construct_res_list()

# 2. Problem: state equation, objective, control box.
pde = PDELinear(
    num_state_dof=N, lhs_mat=K, control_ops=[M],
    rhs_vec=fem.rhs_vec_free(f), state_lump_diag=m,
    control_lump_diags=[m], control_mass_mat=[M], precond=mg)
obj = QuadObjective(
    state_terms=[StateQuadTerm(weight=1.0, mass_mat=M, mass_lump_diag=m,
                               target_vec=fem.nodal_interpolation_free(y_d))],
    control_terms=[ControlQuadTerm(weight=alpha, mass_mat=M, mass_lump_diag=m)])
box = ControlConstraint(lower_bounds=[np.full(N, 0.3)], upper_bounds=[np.full(N, 1.0)])
problem = OCProblem(pde=pde, obj=obj, control_constraint=box)

# 3. Solve and unpack the flat KKT iterate [y | u | p | lambda].
solver = SSNLinear(problem, prox_param=alpha, rtol=1e-8)
sol = solver.solve()
y, u, p, lam = np.split(sol, [N, 2 * N, 3 * N])
print(solver.converged, solver.num_iters, solver.relative_residual)
```

## Other examples

### Time-dependent problems

The script below solves a time-dependent problem with state equation $y_t - \Delta y = u + f$ on $(-1,1)^2 \times (0,1)$, control constraint $u \le 20$ and $\alpha = 0.05$, by backward Euler in time and the semismooth Newton method:

```python
import numpy as np
import scipy.sparse as sp
from ocpde.fem.domain.unit_square import UnitSquareTriPartitionDirichlet
from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import TriangleP1Multigrid
from ocpde.problems import ControlConstraint, OCProblem
from ocpde.results import SolverResult
from ocpde.solvers import SSNLinear
from ocpde.spacetime import BackwardEuler, TDPDELinear, TimeHomoQuadObjective

alpha, T, u_b = 0.05, 1.0, 20.0
ev = np.pi**2 / 2                            # -Δc = ev c on (-1, 1)^2
A, B = 1 / (ev * alpha), 1 / ((1 + ev) * alpha)
c = lambda x: np.prod(np.cos(0.5 * np.pi * x), axis=-1, keepdims=True)
u_exact = lambda x, t: np.minimum((np.exp(T) - np.exp(t)) * c(x) / alpha, u_b)
f = lambda x, t: (np.exp(T) - np.exp(t)) * c(x) / alpha - u_exact(x, t)
y_d = lambda x, t: ((ev + A) * np.exp(T) + (1 - ev - B) * np.exp(t)) * c(x)
y_0 = lambda x: (A * np.exp(T) - B) * c(x)

class Square(UnitSquareTriPartitionDirichlet):    # coarse mesh of (-1, 1)^2
    node = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])

# 1. Assemble the spatial P1 operators and a multigrid V-cycle.
fem = UnitSquareTriMeshP1(discret_level=6, coarse_partition=Square())
K = fem.stiffness_free(lambda x: np.eye(2))
m = np.asarray(fem.mass_lumped_free().diagonal())
M = sp.diags(m, format="csr")
coords = fem.node[fem.free_dof, :]
mg = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
mg.construct_res_list()

# 2. Semi-discrete PDE M y' + K y = M u + M f, discretized by backward Euler; the
#    V-cycle is wrapped into forward and transpose block-bidiagonal sweeps.
tdpde = TDPDELinear(
    lhs_mat_1=M, lhs_mat_0=K, control_ops=[M],
    rhs_vec=lambda t: m * f(coords, t).ravel(),
    initial=y_0(coords).ravel(), free_coords=coords)
pde, layout = tdpde.discretize(BackwardEuler(n_t=128, t_final=T),
                               spatial_precond=mg, install_as="precond")

# 3. Space-time objective and control box.
obj = TimeHomoQuadObjective(layout, state_hess=M, control_hess=M,
                            state_target=y_d, control_weight=alpha,
                            state_hess_lump=m, control_hess_lump=m)
n = layout.num_state_dof
box = ControlConstraint(lower_bounds=[np.full(n, -np.inf)],
                        upper_bounds=[np.full(n, u_b)])
problem = OCProblem(pde=pde, obj=obj, control_constraint=box)

# 4. Solve and reshape the control to an (n_t, n_space) grid.
solver = SSNLinear(problem, prox_param=alpha)
res = SolverResult.from_flat(solver.solve(), problem, layout)
U = res.control_grid()
U_exact = layout.nodal_interpolation(u_exact).reshape(U.shape)
print(solver.converged, solver.num_iters, np.abs(U - U_exact).max() / u_b)
```

### State constraints

The script below solves a state-constrained problem with state equation $-\Delta y = u$ on the unit square, state constraint $y \le 0.1$, $y_d = \sin(2\pi x_1 x_2)$ and $\alpha = 10^{-2}$ by Moreau–Yosida regularization.
Each regularized problem is solved by semismooth Newton with a Chebyshev-smoothed multigrid preconditioner:

```python
import numpy as np
import scipy.sparse as sp
from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import TriangleP1ChebyshevMultigrid
from ocpde.problems import (
    ControlQuadTerm, OCProblem, PDELinear, QuadObjective, StateConstraint,
    StateQuadTerm)
from ocpde.solvers import MoreauYosida

alpha, y_b = 1e-2, 0.1
y_d = lambda x: np.sin(2 * np.pi * x[:, [0]] * x[:, [1]])

# 1. Assemble: P1 operators and two composed Chebyshev-smoothed V-cycles.
fem = UnitSquareTriMeshP1(discret_level=7)
N = fem.num_free_dof
K = fem.stiffness_free(lambda x: np.eye(2))
m = np.asarray(fem.mass_lumped_free().diagonal())
M = sp.diags(m, format="csr")
mg = TriangleP1ChebyshevMultigrid(fem.mesh_list, fem.fe_space_list, n_cycles=2)
mg.construct_res_list()

# 2. Problem with an upper state bound and no control box.
pde = PDELinear(
    num_state_dof=N, lhs_mat=K, control_ops=[M], rhs_vec=np.zeros(N),
    state_lump_diag=m, control_lump_diags=[m], control_mass_mat=[M],
    precond=mg)
obj = QuadObjective(
    state_terms=[StateQuadTerm(weight=1.0, mass_mat=M, mass_lump_diag=m,
                               target_vec=fem.nodal_interpolation_free(y_d))],
    control_terms=[ControlQuadTerm(weight=alpha, mass_mat=M, mass_lump_diag=m)])
sbox = StateConstraint(np.full(N, -np.inf), np.full(N, y_b))
problem = OCProblem(pde=pde, obj=obj, state_constraint=sbox)

# 3. Penalty path eps = 1e-2, ..., 1e-8; stops at the first stage passing the KKT test.
driver = MoreauYosida(problem, epsilon=[10.0**-k for k in range(2, 9)], rtol=1e-4)
y, u, p, lam = np.split(driver.solve(), [N, 2 * N, 3 * N])
print(driver.converged, driver.stop_reason, y.max())
```

### FEniCSx assembly

`FenicsxLinearPDE` in `ocpde.fem.utils.fenicsx` assembles a linear state equation $a(y,v) = b(u,v) + L(v)$ from UFL forms on a DOLFINx mesh.
The demo scripts named `*_fenicsx*.py` contain complete examples.

### Demo scripts

`examples/` contains more than 100 standalone scripts, grouped by solver.

```bash
python examples/ssn/elliptic_ssn.py                               # runs from any directory
python examples/cp/elliptic_bndctrl_lshape_cp_fenicsx_amg.py      # boundary control, L-shaped domain
python examples/admm/convdiff_neumann_disk_admm_fenicsx_amg.py    # convection–diffusion, Gmsh disk
python examples/alm/parabolic_scd2_alm_ssn.py                     # parabolic, state constraint
```

Besides the benchmark problems of the review article, the scripts cover boundary control, non-convex domains, unstructured Gmsh meshes, convection–diffusion, semilinear and bilinear state equations, and direct, geometric multigrid and algebraic multigrid solvers/preconditioners.

## Extension and customization

**Preconditioners.** A preconditioner implements the two methods below and can be attached to a PDE or passed to the time discretization:

```python
from ocpde.preconditioners.base import Preconditioner

class MyPreconditioner(Preconditioner):
    def set_matrix(self, matrix, *args, **kwargs):
        """Receive the forward operator and build internal data."""
    def solve(self, rhs, *args, **kwargs):
        """Apply the approximate inverse (the transposed inverse for an adjoint preconditioner)."""
```

**Algorithmic parameters.** Some algorithmic parameters, e.g., the ADMM penalty β, accept a user-specified rule or an automatic adaptive rule in place of a fixed value.

**Callbacks.** Subclass `ocpde.solvers.Callback` and pass `callbacks=[...]` to any solver.
Supported hooks include `on_solve_begin`, `on_solve_end`, and `on_iteration`.
Most solvers can also record a JSON-serializable iteration history with `record_history=True`.

## Reproducing the numerical experiments

The numerical experiments of the review article are organized in three folders:

| Suite | Solvers compared |
|---|---|
| `experiments/unconstrained/` | MINRES, CG, GD, NCG, L-BFGS, Lagrange–Newton |
| `experiments/control_constrained/` | SSN, inexact Uzawa, ADMM, primal-dual |
| `experiments/state_constrained/` | Moreau–Yosida, Lavrentiev, ALM, ADMM |

The following example commands demonstrate how to run them:

```bash
export PYTHONPATH=$PWD:$PWD/src
export OMP_NUM_THREADS=1        # one BLAS thread: reproducible counts and meaningful timings
python -m experiments.state_constrained.cli all --workers 1        # run, then figures and tables
python -m experiments.control_constrained.cli run c2_mesh_independence --workers 4
python -m experiments.unconstrained.cli figures                    # from existing results
```

## Repository layout

```
src/ocpde/
  problems/         Problem definitions: PDEs, objectives, constraints, and the optimal
                    control problem
  spacetime/        Space-time front end: time-dependent PDEs and objectives, time-stepping
                    schemes, sweeps in time as solvers and preconditioners
  solvers/          Solvers, shared KKT stopping conditions (kkt_hilbert), callbacks,
                    step-size rules (line_search/)
  preconditioners/  Preconditioner interface, multigrid, AMG, direct and Krylov spatial solvers
  fem/              Built-in P1 FEM toolbox; FEniCSx/UFL assembly bridge (fem/utils/fenicsx)
  linalg/           MINRES and CG kernels, direct-solve backends, FEM Hilbert-space operators
  results.py        SolverResult, a structured view of the flat solution vector
  diagnostics.py    Iteration histories
  utils/            Stopping rule, validation, vector helpers
examples/<solver>/  Standalone demo scripts
experiments/        Benchmark suites of the review article and their shared harness
tests/              Pytest suite
```
