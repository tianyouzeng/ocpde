"""``TDPDELinear.discretize(spatial_default_solver=...)``.

A single string wires the reused-direct-factorization spatial backend
(:class:`DirectSpatialSolver`) into the block-bidiagonal time sweeps.  These
tests check that the forward (state) and transpose (adjoint) block-bidiagonal
sweeps it produces are exact, and that the option is guarded.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from ocpde.preconditioners.direct import DirectSpatialSolver
from ocpde.spacetime import BackwardEuler, BlkBidiagSweep, TDPDELinear


def _tiny_tdpde(n_space=6):
    """A small SPD backward-Euler heat problem (1-D Laplacian + lumped mass)."""
    lump = np.linspace(1.0, 2.0, n_space)
    M_op = sp.diags(lump, format="csr")
    # SPD tridiagonal stiffness (1-D Dirichlet Laplacian).
    K = sp.diags(
        [-np.ones(n_space - 1), 2.0 * np.ones(n_space), -np.ones(n_space - 1)],
        offsets=[-1, 0, 1], format="csr",
    )
    rng = np.random.default_rng(0)
    return TDPDELinear(
        lhs_mat_1=M_op, lhs_mat_0=K, control_ops=[M_op],
        initial=rng.standard_normal(n_space),
    )


@pytest.mark.parametrize("solver", ["direct", "cholmod"])
def test_spatial_default_solver_exact_forward_and_adjoint(solver):
    if solver == "cholmod":
        pytest.importorskip("sksparse")
    tdpde = _tiny_tdpde()
    scheme = BackwardEuler(n_t=5, t_final=1.0)
    pde, layout = tdpde.discretize(scheme, spatial_default_solver=solver)

    K_stacked = sp.csr_matrix(pde.lhs_mat)
    n = layout.num_state_dof
    rng = np.random.default_rng(1)
    b = rng.standard_normal(n)

    # Forward block-bidiagonal substitution: K y = b.
    y = np.asarray(pde.state_solve(b)).reshape(-1)
    assert np.linalg.norm(K_stacked @ y - b, np.inf) < 1e-9

    # Transpose block-bidiagonal substitution: K^T p = b.
    p = np.asarray(pde.adjoint_solve(b)).reshape(-1)
    assert np.linalg.norm(K_stacked.T @ p - b, np.inf) < 1e-9


def test_spatial_default_solver_matches_explicit_backend():
    """The string opt-in is just a sweep over an internal DirectSpatialSolver."""
    tdpde = _tiny_tdpde()
    scheme = BackwardEuler(n_t=4, t_final=1.0)
    pde_str, layout = tdpde.discretize(scheme, spatial_default_solver="direct")
    sweep = BlkBidiagSweep(
        DirectSpatialSolver("direct"), n_blocks=layout.n_t,
        block_size=layout.n_space, assume_constant_diag=True,
    )
    sweep.set_matrix(pde_str.lhs_mat)
    b = np.random.default_rng(2).standard_normal(layout.num_state_dof)
    np.testing.assert_allclose(
        np.asarray(pde_str.state_solve(b)).reshape(-1),
        np.asarray(sweep.solve(b)).reshape(-1),
        rtol=0, atol=1e-12,
    )


def test_spatial_default_solver_nonsymmetric_adjoint_exact():
    """The adjoint roles factor D^T: exact also for non-symmetric spatial K."""
    n_space = 6
    lump = np.linspace(1.0, 2.0, n_space)
    M_op = sp.diags(lump, format="csr")
    K = sp.diags(
        [-np.ones(n_space - 1), 2.0 * np.ones(n_space), -np.ones(n_space - 1)],
        offsets=[-1, 0, 1], format="csr",
    )
    C = 0.4 * sp.diags(np.ones(n_space - 1), 1, format="csr")   # advection
    tdpde = TDPDELinear(
        lhs_mat_1=M_op, lhs_mat_0=(K + C).tocsr(), control_ops=[M_op],
        initial=np.random.default_rng(0).standard_normal(n_space),
    )
    scheme = BackwardEuler(n_t=5, t_final=1.0)
    pde, layout = tdpde.discretize(
        scheme, spatial_default_solver="direct", install_as="both")

    K_stacked = sp.csr_matrix(pde.lhs_mat)
    asym = abs(K_stacked - K_stacked.T)
    assert asym.nnz and asym.max() > 1e-8
    b = np.random.default_rng(1).standard_normal(layout.num_state_dof)

    # Solver-role adjoint closure: K^T p = b, exactly.
    p = np.asarray(pde.adjoint_solve(b)).reshape(-1)
    assert np.linalg.norm(K_stacked.T @ p - b, np.inf) < 1e-9

    # Adjoint preconditioner (set_matrix receives the forward matrix).
    pde.adjoint_precond.set_matrix(K_stacked)
    p2 = np.asarray(pde.adjoint_precond.solve(b)).reshape(-1)
    assert np.linalg.norm(K_stacked.T @ p2 - b, np.inf) < 1e-9


def test_spatial_default_solver_conflicts_with_spatial_precond():
    tdpde = _tiny_tdpde()
    scheme = BackwardEuler(n_t=3, t_final=1.0)
    with pytest.raises(ValueError, match="not both"):
        tdpde.discretize(
            scheme,
            spatial_precond=DirectSpatialSolver("direct"),
            spatial_default_solver="direct",
        )


def test_direct_spatial_solver_rejects_unknown_backend():
    with pytest.raises(ValueError, match="'direct' or 'cholmod'"):
        DirectSpatialSolver("superlu")
