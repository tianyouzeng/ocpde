"""Tests for solver callbacks: the CallbackList contract, the SSN hooks and stop
requests, their nesting inside MoreauYosida, the same contract on every other
solver and driver, and the stopping-test events of the kkt_hilbert criteria."""

import sys
import time
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ocpde.preconditioners.base import Preconditioner
from ocpde.problems import (
    ControlConstraint,
    ControlQuadTerm,
    OCProblem,
    PDELinear,
    PDENonlinear,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers import Callback, CallbackList
from ocpde.solvers.moreau_yosida import MoreauYosida
from ocpde.solvers.ssn.solver import SSNLinear
from ocpde.solvers.ssn_nonlinear import SSNNonlinear

N = 40
ALPHA = 1e-2
PATH = (1e-2, 1e-3, 1e-4)


class ExactPrecond(Preconditioner):
    """Exact-LU shim standing in for a multigrid V-cycle."""

    def set_matrix(self, matrix, *a, **k):
        self._fac = spla.factorized(sp.csc_matrix(matrix))

    def solve(self, rhs, *a, **k):
        return self._fac(np.asarray(rhs).reshape(-1))


def _grid():
    h = 1.0 / (N + 1)
    K = sp.csr_matrix(sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(N, N)) / h)
    m = np.full(N, h)
    return K, sp.csr_matrix(sp.diags(m)), m, np.linspace(h, 1 - h, N)


def _objective(M, m, x):
    return QuadObjective(
        state_terms=[StateQuadTerm(1.0, M, 0.3 * np.sin(np.pi * x), m)],
        control_terms=[ControlQuadTerm(ALPHA, M, m)])


def _box(upper):
    return ControlConstraint(
        lower_bounds=[np.full(N, 0.02)], upper_bounds=[np.full(N, upper)])


def _linear_problem(state_box=False):
    K, M, m, x = _grid()
    pde = PDELinear(
        num_state_dof=N, lhs_mat=K, control_ops=[M], rhs_vec=np.zeros(N),
        state_lump_diag=m, control_lump_diags=[m], control_mass_mat=[M],
        precond=ExactPrecond())
    # Without the state box the upper control bound binds at the peak; with
    # it, the state bound takes over and the control box is kept slack.
    sc = (StateConstraint(np.full(N, -np.inf), np.full(N, 0.05))
          if state_box else None)
    return OCProblem(
        pde=pde, obj=_objective(M, m, x),
        control_constraint=_box(5.0 if state_box else 1.0),
        state_constraint=sc)


def _nonlinear_problem():
    K, M, m, x = _grid()
    pde = PDENonlinear(
        num_state_dof=N,
        residual=lambda y, u: K @ y + m * y**3 - M @ u,
        jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
        jac_control=lambda y, u: [(-M).tocsr()],
        control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
        control_mass_mat=[M],
        hess_state_state=lambda y, u, p: sp.diags(6.0 * m * y * p).tocsr(),
        hess_state_state_lump=lambda y, u, p: 6.0 * m * y * p,
        linearized_state_precond=ExactPrecond())
    return OCProblem(pde=pde, obj=_objective(M, m, x),
                     control_constraint=_box(1.0))


def _ssn(problem, **kw):
    cls = SSNLinear if isinstance(problem.pde, PDELinear) \
        else SSNNonlinear
    mode = "linear" if cls is SSNLinear else "hilbert"
    return cls(problem, prox_param=ALPHA, kkt_residual_mode=mode,
               verbose=False, **kw)


def _my(problem=None, **kw):
    kw.setdefault("stop_criterion", "path")
    return MoreauYosida(
        problem or _linear_problem(state_box=True), kw.pop("path", PATH),
        rtol=1e-8, atol=1e-12, kkt_residual_mode="linear", verbose=False,
        subproblem_solver_opts={"prox_param": ALPHA}, **kw)


class Recorder(Callback):
    """Log every hook as (hook, solver class, k) plus what it read."""

    def __init__(self):
        self.log = []
        self.iterates = []

    def on_solve_begin(self, solver):
        self.log.append(("begin", type(solver).__name__, None))

    def on_iteration(self, solver, k, iterate):
        self.log.append(("iter", type(solver).__name__, k))
        self.iterates.append(iterate.copy())

    def on_solve_end(self, solver):
        self.log.append(("end", type(solver).__name__, solver.stop_reason))


class StopAt(Callback):
    """Request a stop at iteration ``k`` of solvers of type ``cls``."""

    def __init__(self, k, cls=object):
        self.k, self.cls = k, cls

    def on_iteration(self, solver, k, iterate):
        return isinstance(solver, self.cls) and k == self.k


class TestCallbackList:
    def test_rejects_non_callbacks(self):
        with pytest.raises(TypeError, match="Callback instances"):
            CallbackList([print])

    def test_every_callback_sees_a_stopping_event(self):
        rec = Recorder()
        cbs = CallbackList([StopAt(1), rec])
        assert cbs.iteration(None, 1, np.zeros(3)) is True
        assert cbs.iteration(None, 2, np.zeros(3)) is False
        assert [e[2] for e in rec.log] == [1, 2]

    def test_iterate_is_a_read_only_view(self):
        seen = []

        class Writer(Callback):
            def on_iteration(self, solver, k, iterate):
                seen.append(iterate)
                iterate[0] = 1.0

        x = np.zeros(3)
        with pytest.raises(ValueError):
            CallbackList([Writer()]).iteration(None, 1, x)
        assert np.shares_memory(seen[0], x) and x[0] == 0.0

    def test_tested_point_is_read_only(self):
        class Writer(Callback):
            def on_test_end(self, solver, point, result):
                point[1][0] = 1.0

        u = np.zeros(3)
        with pytest.raises(ValueError):
            CallbackList([Writer()]).test_end(None, (u, u, u), None)
        assert u[0] == 0.0

    def test_list_is_shared(self):
        rec = Recorder()
        inner = CallbackList(CallbackList([rec]))
        inner.solve_begin(None)
        assert len(inner) == 1 and rec.log == [("begin", "NoneType", None)]


@pytest.mark.parametrize("make", [_linear_problem, _nonlinear_problem])
class TestSSN:
    def test_hooks_bracket_the_iterations(self, make):
        rec = Recorder()
        seen = []

        class Reader(Callback):
            def on_iteration(self, solver, k, iterate):
                seen.append((k, solver.num_iters, solver.relative_residual))

        solver = _ssn(make(), callbacks=[rec, Reader()])
        w = solver.solve()
        n = solver.num_iters
        name = type(solver).__name__
        assert solver.converged and solver.stop_reason == "converged"
        assert rec.log == ([("begin", name, None)]
                           + [("iter", name, k) for k in range(1, n + 1)]
                           + [("end", name, "converged")])
        assert all(k == num for k, num, _ in seen)
        assert seen[-1][2] == solver.relative_residual
        np.testing.assert_array_equal(rec.iterates[-1], w)

    def test_callbacks_do_not_change_the_solve(self, make):
        w0 = _ssn(make()).solve()
        w1 = _ssn(make(), callbacks=[Recorder()]).solve()
        np.testing.assert_array_equal(w0, w1)

    def test_stop_request(self, make):
        rec = Recorder()
        solver = _ssn(make(), callbacks=[StopAt(2), rec])
        w = solver.solve()
        assert solver.num_iters == 2
        assert not solver.converged and solver.stop_reason == "callback"
        np.testing.assert_array_equal(w, rec.iterates[-1])
        assert rec.log[-1] == ("end", type(solver).__name__, "callback")

    def test_convergence_wins_over_a_stop_request(self, make):
        ref = _ssn(make())
        ref.solve()
        solver = _ssn(make(), callbacks=[StopAt(ref.num_iters)])
        solver.solve()
        assert solver.converged and solver.stop_reason == "converged"

    def test_max_iter(self, make):
        solver = _ssn(make(), max_iter=1)
        solver.solve()
        assert solver.stop_reason == "max_iter"

    def test_step_cost_and_active_set_are_public(self, make):
        calls = [0]
        rows = []

        class Reader(Callback):
            seen = 0

            def on_iteration(self, solver, k, iterate):
                _, _, _, where_active = solver.get_active_set(iterate)
                rows.append((solver.last_precond_applications,
                             calls[0] - self.seen, len(where_active)))
                self.seen = calls[0]

        solver = _ssn(make(), callbacks=[Reader()])
        precond = solver.newton_system_precond

        def counted(r, w):
            calls[0] += 1
            return precond(r, w)

        solver.newton_system_precond = counted
        solver.solve()
        # Every application of the step counts, the MINRES probe's included.
        assert all(n == d > 0 for n, d, _ in rows)
        assert rows[-1][2] > 0


class TestMoreauYosidaNesting:
    def test_backend_events_arrive_inside_their_stage(self):
        rec = Recorder()
        driver = _my(callbacks=[rec])
        driver.solve()
        assert driver.converged
        expected = [("begin", "MoreauYosida", None)]
        for s, record in enumerate(driver.history, 1):
            expected += [("begin", "SSNLinear", None)]
            expected += [("iter", "SSNLinear", k)
                         for k in range(1, record.num_newton_iters + 1)]
            expected += [("end", "SSNLinear", "converged"),
                         ("iter", "MoreauYosida", s)]
        expected += [("end", "MoreauYosida", "converged")]
        assert rec.log == expected

    def test_each_level_reads_its_own_state(self):
        reads = []

        class Reader(Callback):
            def on_iteration(self, solver, k, iterate):
                if isinstance(solver, MoreauYosida):
                    reads.append(("stage", k, solver.history[-1].epsilon,
                                  len(solver.history)))
                else:
                    reads.append(("newton", solver.problem.obj.epsilon))

        driver = _my(callbacks=[Reader()])
        driver.solve()
        stages = [r for r in reads if r[0] == "stage"]
        assert [r[2] for r in stages] == list(PATH)
        assert all(k == n for _, k, _, n in stages)
        # Every Newton step reports the epsilon of the stage it belongs to.
        assert [r[1] for r in reads if r[0] == "newton"] == [
            rec.epsilon for rec in driver.history
            for _ in range(rec.num_newton_iters)]

    def test_backend_stop_fails_the_stage(self):
        class StopStage2(Callback):
            def on_iteration(self, solver, k, iterate):
                return (isinstance(solver, SSNLinear)
                        and solver.problem.obj.epsilon == PATH[1] and k == 2)

        driver = _my(callbacks=[StopStage2()])
        driver.solve()
        assert len(driver.history) == 2
        assert driver.history[-1].fail_reason == "backend stopped by a callback"
        assert driver.history[-1].num_newton_iters == 2
        assert driver.stop_reason == "stage_failed" and not driver.converged

    @pytest.mark.parametrize("stop_criterion", ["path", "kkt"])
    def test_driver_stop(self, stop_criterion):
        driver = _my(callbacks=[StopAt(1, MoreauYosida)],
                     stop_criterion=stop_criterion)
        driver.solve()
        assert len(driver.history) == 1
        assert driver.stop_reason == "callback" and not driver.converged

    def test_stop_at_the_last_stage_completes_the_path(self):
        driver = _my(callbacks=[StopAt(len(PATH), MoreauYosida)])
        driver.solve()
        assert driver.converged and driver.stop_reason == "converged"

    def test_callbacks_are_driver_owned(self):
        with pytest.raises(ValueError, match="driver-owned"):
            MoreauYosida(_linear_problem(state_box=True), 1e-2,
                         subproblem_solver_opts={"callbacks": []})


class TestGuardAndRestart:
    """A user guard stops a stage's SSN on its public state; the caller
    restarts the path from the last converged stage."""

    class Guard(Callback):
        def __init__(self, eps_limit, max_steps):
            self.eps_limit, self.max_steps = eps_limit, max_steps
            self.last_good = None
            self.tripped = None

        def on_iteration(self, solver, k, iterate):
            if isinstance(solver, MoreauYosida):
                if solver.history[-1].converged:
                    self.last_good = iterate.copy()
                return False
            if (solver.problem.obj.epsilon <= self.eps_limit
                    and solver.num_iters >= self.max_steps
                    and solver.relative_residual > solver.rtol):
                self.tripped = solver.problem.obj.epsilon
                return True
            return False

    def test_restart_reproduces_the_uninterrupted_path(self):
        w_ref = _my().solve()

        guard = self.Guard(eps_limit=PATH[1], max_steps=2)
        driver = _my(callbacks=[guard])
        driver.solve()
        assert driver.stop_reason == "stage_failed"
        assert guard.tripped == PATH[1]

        rest = tuple(e for e in PATH if e <= guard.tripped)
        retry = _my(path=rest, iter_init=guard.last_good)
        w = retry.solve()
        assert retry.converged
        np.testing.assert_array_equal(w, w_ref)


# ---------------------------------------------------------------------------
# Every other solver: the same contract
# ---------------------------------------------------------------------------
from ocpde import solvers as S  # noqa: E402
from ocpde.linalg.cg import CG as CGKernel  # noqa: E402
from ocpde.linalg.minres import MINRES as MINRESKernel  # noqa: E402
from ocpde.solvers.lavrentiev.subproblem import LavrentievSSN  # noqa: E402


def _uc_problem(nonlinear=False, control_box=False):
    """Tracking problem whose target is not a Laplace eigenvector, so that the
    Krylov and line-search solvers take several steps."""
    K, M, m, x = _grid()
    obj = QuadObjective(
        state_terms=[StateQuadTerm(1.0, M, np.where(x < 0.4, 0.3, -0.1), m)],
        control_terms=[ControlQuadTerm(ALPHA, M, m)])
    if nonlinear:
        return OCProblem(pde=_nonlinear_problem().pde, obj=obj)
    pde = PDELinear(
        num_state_dof=N, lhs_mat=K, control_ops=[M], rhs_vec=np.zeros(N),
        state_lump_diag=m, control_lump_diags=[m], control_mass_mat=[M],
        precond=ExactPrecond(), default_solver="direct")
    return OCProblem(
        pde=pde, obj=obj, control_constraint=_box(1.0) if control_box else None)


def _state_box_only():
    p = _linear_problem(state_box=True)
    return OCProblem(pde=p.pde, obj=p.obj,
                     state_constraint=p.state_constraint)


_Q = dict(verbose=False)
# name -> (factory(callbacks), the part of the output equal to the last
# iterate after a stop: "flat" the whole output, "u" the control block, "yup"
# the [y, u, p] blocks, None no such relation).
SOLVERS = {
    "InexactUzawaLinear": (lambda cb: S.InexactUzawaLinear(
        _linear_problem(), kkt_residual_mode="hilbert", callbacks=cb, **_Q),
        "flat"),
    "InexactUzawaNonlinear": (lambda cb: S.InexactUzawaNonlinear(
        _nonlinear_problem(), kkt_residual_mode="hilbert", callbacks=cb, **_Q),
        "flat"),
    "ADMM-linear": (lambda cb: S.ADMMLinear(
        _uc_problem(control_box=True), subproblem_tol=1e-6, callbacks=cb,
        **_Q), None),
    "ADMM-nonlinear": (lambda cb: S.ADMMLinear(
        _nonlinear_problem(), callbacks=cb, **_Q), None),
    "ADMMNonlinear": (lambda cb: S.ADMMNonlinear(
        _nonlinear_problem(), callbacks=cb, **_Q), None),
    "CPLinear": (lambda cb: S.CPLinear(
        _linear_problem(), callbacks=cb, **_Q), None),
    "CPNonlinear": (lambda cb: S.CPNonlinear(
        _nonlinear_problem(), pdesol_op_norm=1.0, callbacks=cb, **_Q), None),
    "NewtonLinear": (lambda cb: S.NewtonLinear(
        _uc_problem(), minres_rtol=1e-2, callbacks=cb, **_Q), "flat"),
    "NewtonNonlinear": (lambda cb: S.NewtonNonlinear(
        _uc_problem(nonlinear=True), callbacks=cb, **_Q), "flat"),
    "MINRES-native": (lambda cb: S.MINRES(
        _uc_problem(), callbacks=cb, **_Q), "flat"),
    "MINRES-hilbert": (lambda cb: S.MINRES(
        _uc_problem(), kkt_residual_mode="hilbert", callbacks=cb, **_Q),
        "flat"),
    "CG": (lambda cb: S.CG(_uc_problem(), callbacks=cb, **_Q), "u"),
    "GradientDescent": (lambda cb: S.GradientDescent(
        _uc_problem(), atol=1e-8, stepsize_rule="bb1", callbacks=cb, **_Q),
        "u"),
    "NCG": (lambda cb: S.NCG(
        _uc_problem(), atol=1e-8, callbacks=cb, **_Q), "u"),
    "LBFGS": (lambda cb: S.LBFGS(
        _uc_problem(), atol=1e-8, callbacks=cb, **_Q), "u"),
    "LavrentievSSN": (lambda cb: LavrentievSSN(
        _state_box_only(), eps=1e-3, callbacks=cb, **_Q), "flat"),
    "ALM": (lambda cb: S.ALM(
        _linear_problem(state_box=True), callbacks=cb,
        subproblem_solver_opts={"prox_param": ALPHA}, **_Q), "flat"),
    "Lavrentiev": (lambda cb: S.Lavrentiev(
        _state_box_only(), callbacks=cb, **_Q), "yup"),
    "ADMMSC": (lambda cb: S.ADMMSC(
        _state_box_only(), rtol=1e-2, beta="adaptive", callbacks=cb, **_Q),
        "u"),
}


def _own(rec, solver):
    """The events ``solver``'s own class emitted, in order."""
    name = type(solver).__name__
    return [e for e in rec.log if e[1] == name]


def _matching_part(w, solver, last, part):
    n_y, n_u = N, N
    if part == "flat":
        return w, last
    if part == "u":
        return w[n_y:n_y + n_u], last
    return w[:2 * n_y + n_u], last[:2 * n_y + n_u]


@pytest.mark.parametrize("name", list(SOLVERS))
class TestEverySolver:
    def test_hooks_bracket_the_iterations(self, name):
        rec = Recorder()
        solver = SOLVERS[name][0]([rec])
        solver.solve()
        own = _own(rec, solver)
        cls = type(solver).__name__
        ks = [e[2] for e in own[1:-1]]
        assert own[0] == ("begin", cls, None)
        assert own[-1] == ("end", cls, solver.stop_reason)
        assert ks == list(range(1, len(ks) + 1)) and len(ks) >= 2
        assert all(e[0] == "iter" for e in own[1:-1])
        for attr in ("num_iters", "num_inner_iter", "num_iter"):
            count = getattr(solver, attr, None)
            if isinstance(count, int):
                assert count == len(ks)
                break

    def test_callbacks_do_not_change_the_solve(self, name):
        make = SOLVERS[name][0]
        np.testing.assert_array_equal(make(()).solve(),
                                      make([Recorder()]).solve())

    def test_stop_request(self, name):
        make, part = SOLVERS[name]
        stop, rec = StopAt(1), Recorder()
        solver = make([stop, rec])
        stop.cls = type(solver)
        w = solver.solve()
        own = _own(rec, solver)
        assert solver.stop_reason == "callback"
        assert not getattr(solver, "converged", False)
        assert [e[2] for e in own if e[0] == "iter"] == [1]
        assert own[-1] == ("end", type(solver).__name__, "callback")
        if part is not None:
            last = [it for e, it in zip(
                [e for e in rec.log if e[0] == "iter"], rec.iterates)
                if e[1] == type(solver).__name__][-1]
            got, want = _matching_part(w, solver, last, part)
            np.testing.assert_array_equal(got, want)

    def test_own_stop_wins_over_a_stop_request(self, name):
        make = SOLVERS[name][0]
        rec = Recorder()
        ref = make([rec])
        w_ref = ref.solve()
        n = len([e for e in _own(rec, ref) if e[0] == "iter"])
        stop = StopAt(n)
        solver = make([stop])
        stop.cls = type(solver)
        w = solver.solve()
        assert ref.stop_reason != "max_iter"
        # scipy runs the native MINRES test out of the solver's sight.
        expected = "callback" if name == "MINRES-native" else ref.stop_reason
        assert solver.stop_reason == expected
        np.testing.assert_array_equal(w, w_ref)


@pytest.mark.parametrize("name,inner", [
    ("ADMM-linear", "CG"), ("ADMM-nonlinear", "GradientDescent"),
    ("ADMMNonlinear", "GradientDescent"), ("ADMMSC", "CG"),
    ("ALM", "SSNLinear"), ("Lavrentiev", "LavrentievSSN")])
class TestDriverNesting:
    def test_one_inner_solve_per_driver_iteration(self, name, inner):
        rec = Recorder()
        driver = SOLVERS[name][0]([rec])
        driver.solve()
        outer = type(driver).__name__
        levels = [(e[0], e[1]) for e in rec.log
                  if e[1] == outer or (e[1] == inner and e[0] != "iter")]
        n = len([e for e in levels if e == ("iter", outer)])
        assert levels == ([("begin", outer)]
                          + [("begin", inner), ("end", inner),
                             ("iter", outer)] * n
                          + [("end", outer)])

    def test_inner_stop_ends_only_the_inner_solver(self, name, inner):
        class StopInner(Callback):
            def on_iteration(self, solver, k, iterate):
                return type(solver).__name__ == inner

        rec = Recorder()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            driver = SOLVERS[name][0]([StopInner(), rec])
            driver.solve()
        inner_ends = {e[2] for e in rec.log if e[0] == "end" and e[1] == inner}
        assert "callback" in inner_ends
        assert inner_ends <= {"callback", "converged"}
        assert driver.stop_reason != "callback"


@pytest.mark.parametrize("driver", [S.ALM, S.Lavrentiev])
def test_callbacks_are_reserved_backend_options(driver):
    with pytest.raises(ValueError, match="'callbacks'"):
        driver(_state_box_only() if driver is S.Lavrentiev
               else _linear_problem(state_box=True),
               subproblem_solver_opts={"callbacks": []}, verbose=False)


def test_cg_kernel_callback_needs_an_abstract_space():
    with pytest.raises(ValueError, match="abstract"):
        CGKernel(np.eye(3), np.ones(3),
                 iterate_callback=lambda k, x: False).solve()


# ---------------------------------------------------------------------------
# Stopping-test events of the kkt_hilbert criteria
# ---------------------------------------------------------------------------
from ocpde.solvers import kkt_hilbert as KH  # noqa: E402


class EventLog(Callback):
    """Log every hook as ``(event, solver, result)`` and copy each tested point."""

    def __init__(self):
        self.log = []
        self.points = []

    def on_solve_begin(self, solver):
        self.log.append(("begin", solver, None))

    def on_iteration(self, solver, k, iterate):
        self.log.append(("iter", solver, None))

    def on_solve_end(self, solver):
        self.log.append(("end", solver, None))

    def on_test_begin(self, solver):
        self.log.append(("test_begin", solver, None))

    def on_test_end(self, solver, point, result):
        self.log.append(("test_end", solver, result))
        self.points.append(tuple(a.copy() for a in point))


class StopTestTimer(Callback):
    """Time and count the stopping tests of the outermost solver."""

    def __init__(self):
        self.top, self.count, self.seconds = None, 0, 0.0

    def on_solve_begin(self, solver):
        if self.top is None:
            self.top = solver

    def on_test_begin(self, solver):
        if solver is self.top:
            self._t0 = time.perf_counter()

    def on_test_end(self, solver, point, result):
        if solver is self.top:
            self.seconds += time.perf_counter() - self._t0
            self.count += 1


@pytest.fixture
def evaluations(monkeypatch):
    """Record every ``evaluate`` of the two criterion classes as
    ``(criterion, result, (y, u, p))``, in call order."""
    seen = []
    for cls in (KH.KKTStopCrit,
                KH.KKTStopCritSC):
        def evaluate(self, *args, _evaluate=cls.evaluate, **kw):
            result = _evaluate(self, *args, **kw)
            seen.append((self, result, tuple(np.array(a) for a in args[:3])))
            return result
        monkeypatch.setattr(cls, "evaluate", evaluate)
    return seen


# Every solver class that builds a kkt_hilbert criterion, set to stop on it.
KKT_SOLVERS = {
    "SSNLinear": lambda cb: S.SSNLinear(
        _linear_problem(), prox_param=ALPHA, kkt_residual_mode="linear",
        callbacks=cb, **_Q),
    "SSNNonlinear": lambda cb: S.SSNNonlinear(
        _nonlinear_problem(), prox_param=ALPHA, kkt_residual_mode="hilbert",
        callbacks=cb, **_Q),
    "MINRES": SOLVERS["MINRES-hilbert"][0],
    "NewtonNonlinear": lambda cb: S.NewtonNonlinear(
        _uc_problem(nonlinear=True), kkt_residual_mode="hilbert",
        callbacks=cb, **_Q),
    "InexactUzawaLinear": lambda cb: S.InexactUzawaLinear(
        _linear_problem(), kkt_residual_mode="linear", callbacks=cb, **_Q),
    "InexactUzawaNonlinear": SOLVERS["InexactUzawaNonlinear"][0],
    "ADMM": lambda cb: S.ADMMLinear(
        _uc_problem(control_box=True), subproblem_tol=1e-6,
        stop_criterion="kkt", callbacks=cb, **_Q),
    "ADMMNonlinear": lambda cb: S.ADMMNonlinear(
        _nonlinear_problem(), stop_criterion="kkt", callbacks=cb, **_Q),
    "CPLinear": lambda cb: S.CPLinear(
        _linear_problem(), stop_criterion="both", kkt_residual_mode="linear",
        callbacks=cb, **_Q),
    "CPNonlinear": lambda cb: S.CPNonlinear(
        _nonlinear_problem(), pdesol_op_norm=1.0, stop_criterion="kkt",
        callbacks=cb, **_Q),
    "ALM": lambda cb: S.ALM(
        _linear_problem(state_box=True), stop_criterion="kkt", max_iter=4,
        subproblem_solver_opts={"prox_param": ALPHA,
                                "kkt_residual_mode": "linear"},
        callbacks=cb, **_Q),
    "ADMMSC": lambda cb: S.ADMMSC(
        _state_box_only(), stop_criterion="kkt", rtol=1e-3, max_iter=5,
        callbacks=cb, **_Q),
    "Lavrentiev": SOLVERS["Lavrentiev"][0],
    "MoreauYosida": lambda cb: _my(callbacks=cb, stop_criterion="kkt"),
}


class TestCriterionEvents:
    @pytest.mark.parametrize("state_box", [False, True])
    def test_a_criterion_announces_to_its_owner(self, state_box):
        log, owner = EventLog(), object()
        problem = _linear_problem(state_box=state_box)
        if state_box:
            crit = KH.make_state_kkt_criterion(
                "linear", problem, np.ones(N), callbacks=[log], owner=owner)
            args = (None, 1e-6, 0.0)
        else:
            crit = KH.make_kkt_criterion(
                "linear", problem, callbacks=[log], owner=owner)
            args = (1e-6, 0.0)
        y, u, p = np.ones(N), np.full(N, 0.5), np.zeros(N)
        result = crit.evaluate(y, u, p, *args)
        crit.is_converged(y, u, p, *args)
        assert [(e, s) for e, s, _ in log.log] == [
            ("test_begin", owner), ("test_end", owner)] * 2
        assert log.log[1][2] is result
        for got, want in zip(log.points[0], (y, u, p)):
            np.testing.assert_array_equal(got, want)

    def test_a_criterion_without_callbacks_is_silent(self, evaluations):
        crit = KH.make_kkt_criterion("hilbert", _linear_problem())
        crit.evaluate(np.ones(N), np.ones(N), np.ones(N), 1e-6, 0.0)
        assert len(evaluations) == 1


@pytest.mark.parametrize("name", list(KKT_SOLVERS))
class TestEverySolverTest:
    def test_every_evaluation_is_announced_by_the_running_solver(
            self, name, evaluations):
        log = EventLog()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            KKT_SOLVERS[name]([log]).solve()
        ends = [r for e, _, r in log.log if e == "test_end"]
        assert len(ends) == len(evaluations) > 0
        assert all(a is r for a, (_, r, _) in zip(ends, evaluations))
        for point, (_, _, tested) in zip(log.points, evaluations):
            for got, want in zip(point, tested):
                np.testing.assert_array_equal(got, want)
        running = []
        for i, (event, solver, _) in enumerate(log.log):
            if event == "begin":
                running.append(solver)
            elif event == "end":
                assert running.pop() is solver
            elif event == "test_begin":
                assert solver is running[-1]
                assert log.log[i + 1][:2] == ("test_end", solver)

    def test_callbacks_do_not_change_the_solve(self, name):
        make = KKT_SOLVERS[name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            np.testing.assert_array_equal(make(()).solve(),
                                          make([EventLog()]).solve())


@pytest.mark.parametrize("name", ["ADMM-linear", "ADMMNonlinear", "CPLinear",
                                  "CPNonlinear"])
def test_a_test_after_the_solve_is_announced(name):
    log = EventLog()
    solver = SOLVERS[name][0]([log])
    solver.solve()
    assert not [e for e, _, _ in log.log if e.startswith("test")]
    result = solver.kkt_residual()
    assert log.log[-2:] == [("test_begin", solver, None),
                            ("test_end", solver, result)]


def test_a_timer_separates_the_driver_tests_from_the_stage_tests(evaluations):
    timer = StopTestTimer()
    driver = _my(callbacks=[timer], stop_criterion="kkt")
    t0 = time.perf_counter()
    driver.solve()
    elapsed = time.perf_counter() - t0
    assert timer.top is driver
    assert timer.count == len(driver.history) == len(PATH)
    assert len(evaluations) > timer.count
    assert 0.0 < timer.seconds < elapsed


def test_newton_inner_count_is_public():
    seen = []

    class Reader(Callback):
        def on_iteration(self, solver, k, iterate):
            seen.append(solver.last_linear_iters)

    solver = S.NewtonNonlinear(_uc_problem(nonlinear=True), record_history=True,
                               callbacks=[Reader()], **_Q)
    solver.solve()
    assert seen == [r.aux["inner_iters"] for r in solver.history.records]
    assert all(n > 0 for n in seen)


_NEWTON = {
    "SSNLinear": lambda **kw: _ssn(_linear_problem(), **kw),
    "SSNNonlinear": lambda **kw: _ssn(_nonlinear_problem(), **kw),
    "LavrentievSSN": lambda **kw: LavrentievSSN(
        _state_box_only(), eps=1e-3, **_Q, **kw),
    "NewtonNonlinear": lambda **kw: S.NewtonNonlinear(
        _uc_problem(nonlinear=True), **_Q, **kw),
}


@pytest.mark.parametrize("linear_solver", ["minres", "gmres", "direct"])
@pytest.mark.parametrize("name", list(_NEWTON))
def test_newton_step_krylov_count(name, linear_solver, monkeypatch):
    kernel, seen = [], []

    class Kernel(MINRESKernel):
        def solve(self):
            x = super().solve()
            kernel.append(self.num_iter)
            return x

    class Reader(Callback):
        def on_iteration(self, solver, k, iterate):
            seen.append(solver.last_linear_iters)

    solver = _NEWTON[name](linear_solver=linear_solver, callbacks=[Reader()])
    monkeypatch.setattr(sys.modules[type(solver).__module__], "MINRES", Kernel)
    solver.solve()
    assert solver.linear_solver == linear_solver and seen
    if linear_solver == "minres":
        assert seen == kernel
    if linear_solver == "direct":
        assert seen == [0] * len(seen)
    else:
        assert all(n > 0 for n in seen)


class TuningLog(Callback):
    """Log the tuning events and whether a solve had begun."""

    def __init__(self):
        self.log, self.solving = [], False

    def on_solve_begin(self, solver):
        self.solving = True

    def on_tuning_begin(self, solver):
        self.log.append(("begin", type(solver).__name__, self.solving))

    def on_tuning_end(self, solver):
        self.log.append(("end", type(solver).__name__, self.solving))


# Solvers that choose a parameter themselves: the class that announces it.
_TUNES = {"ADMM-linear": "ADMMLinear", "ADMM-nonlinear": "ADMMLinear",
          "ADMMNonlinear": "ADMMNonlinear", "ADMMSC": "ADMMSC",
          "CPLinear": "CPLinear", "CPNonlinear": "CPNonlinear"}


@pytest.mark.parametrize("name", list(SOLVERS))
def test_parameter_choice_is_announced_by_the_constructor(name):
    log = TuningLog()
    solver = SOLVERS[name][0]([log])
    cls = _TUNES.get(name)
    expected = [("begin", cls, False), ("end", cls, False)] if cls else []
    assert log.log == expected
    solver.solve()
    assert log.log == expected

