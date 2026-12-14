"""``SolverResult.from_flat``: block split of the flat iterate and its status."""

from types import SimpleNamespace

import numpy as np

from ocpde.results import SolverResult


def _problem(n_y=3, sizes=(2, 1)):
    pde = SimpleNamespace(num_state_dof=n_y, num_control_dof=sum(sizes),
                          control_block_sizes=sizes)
    return SimpleNamespace(pde=pde)


def test_splits_the_layout_with_multiplier():
    # [y | u | p | lam] with N_y = 3, N_u = 3.
    sol = np.arange(12.0)
    res = SolverResult.from_flat(sol, _problem())
    np.testing.assert_array_equal(res.state, [0, 1, 2])
    np.testing.assert_array_equal(res.control, [3, 4, 5])
    np.testing.assert_array_equal(res.adjoint, [6, 7, 8])
    np.testing.assert_array_equal(res.multiplier, [9, 10, 11])
    blocks = res.split_control()
    assert [b.tolist() for b in blocks] == [[3, 4], [5]]


def test_layout_without_multiplier_gets_zeros():
    # [y | u | p]: no stored multiplier.
    res = SolverResult.from_flat(np.arange(9.0), _problem())
    np.testing.assert_array_equal(res.adjoint, [6, 7, 8])
    np.testing.assert_array_equal(res.multiplier, np.zeros(3))


def test_status_is_unknown_unless_passed():
    problem = _problem()
    assert SolverResult.from_flat(np.zeros(12), problem).converged is None
    assert SolverResult.from_flat(
        np.zeros(12), problem, converged=False).converged is False
