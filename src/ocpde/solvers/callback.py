"""Callbacks that observe, and may stop, a solver run.

A solver built with ``callbacks=[c1, c2, ...]`` calls, in :meth:`solve`::

    on_solve_begin(solver)               before the first iteration
    on_iteration(solver, k, iterate)     after iteration k's stopping test
    on_solve_end(solver)                 after the last iteration

``iterate`` is a read-only view of the tested iterate, valid during the call
only; everything else is read off ``solver``, whose ``callbacks`` parameter
lists what is current at ``on_iteration``.  A ``True`` from ``on_iteration``
ends that solver with ``converged = False`` and ``stop_reason = "callback"``,
unless the same iteration passed its own test; every callback still sees the
event.

A solver's :mod:`~ocpde.solvers.kkt_hilbert` criterion also calls, around every
evaluation, including one made outside :meth:`solve`::

    on_test_begin(solver)                before the test
    on_test_end(solver, point, result)   after it

``point`` holds read-only views of the tested ``(y, u, p)``, valid during the
call only; ``result`` is the criterion's return value, not yet read into
``solver``.  A native test calls neither hook.

A solver that chooses one of its parameters from the problem data, such as a
default penalty or step size, calls around that computation, in its
constructor::

    on_tuning_begin(solver)              before the choice
    on_tuning_end(solver)                after it

The return values of the test and tuning hooks are ignored; only
``on_iteration`` can request a stop.

A driver hands its callbacks to the solvers it runs: their events arrive
inside the driver's iteration, ``solver`` tells the levels apart, and a stop
request ends only the solver that emitted the event.

Callbacks must not modify the solver.  An exception raised by a callback
propagates out of :meth:`solve` without ``on_solve_end``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Optional, Union

import numpy as np
from numpy.typing import NDArray

__all__ = ["Callback", "CallbackList"]


class Callback:
    '''Base class of solver callbacks; every hook is a no-op until overridden.'''

    def on_solve_begin(self, solver: Any) -> None:
        '''Observe ``solver`` before its first iteration.'''

    def on_iteration(self, solver: Any, k: int,
                     iterate: NDArray) -> Optional[bool]:
        '''Observe iteration ``k``; return ``True`` to stop ``solver``.'''
        return None

    def on_solve_end(self, solver: Any) -> None:
        '''Observe ``solver`` after its last iteration, status already set.'''

    def on_test_begin(self, solver: Any) -> None:
        '''Observe ``solver`` starting a stopping test.'''

    def on_test_end(self, solver: Any, point: tuple[NDArray, ...],
                    result: Any) -> None:
        '''Observe ``solver``'s stopping test at ``point`` returning ``result``.'''

    def on_tuning_begin(self, solver: Any) -> None:
        '''Observe ``solver`` starting to choose a parameter itself.'''

    def on_tuning_end(self, solver: Any) -> None:
        '''Observe ``solver`` having chosen it.'''


def _read_only(a: NDArray) -> NDArray:
    '''Return a read-only view of ``a``.'''
    view = np.asarray(a).view()
    view.flags.writeable = False
    return view


class CallbackList:
    '''The callbacks a solver notifies, in order.

    Parameters
    ----------
    callbacks : iterable of Callback, or CallbackList
        :class:`Callback` instances, or a :class:`CallbackList` whose
        callbacks are shared, so a driver and the solvers it runs notify the
        same objects.
    '''

    def __init__(self, callbacks: Union[Iterable[Callback], "CallbackList"] = ()):
        if isinstance(callbacks, CallbackList):
            self._callbacks: tuple[Callback, ...] = callbacks._callbacks
            return
        items = tuple(callbacks)
        for cb in items:
            if not isinstance(cb, Callback):
                raise TypeError(
                    f"callbacks must be Callback instances; got {cb!r}.")
        self._callbacks = items

    def __len__(self) -> int:
        return len(self._callbacks)

    def solve_begin(self, solver: Any) -> None:
        '''Call every ``on_solve_begin``.'''
        for cb in self._callbacks:
            cb.on_solve_begin(solver)

    def iteration(self, solver: Any, k: int, iterate: NDArray) -> bool:
        '''Call every ``on_iteration`` and return whether any requested a stop.'''
        if not self._callbacks:
            return False
        view = _read_only(iterate)
        stop = False
        for cb in self._callbacks:
            if cb.on_iteration(solver, k, view):
                stop = True
        return stop

    def solve_end(self, solver: Any) -> None:
        '''Call every ``on_solve_end``.'''
        for cb in self._callbacks:
            cb.on_solve_end(solver)

    def test_begin(self, solver: Any) -> None:
        '''Call every ``on_test_begin``.'''
        for cb in self._callbacks:
            cb.on_test_begin(solver)

    def test_end(self, solver: Any, point: tuple[NDArray, ...],
                 result: Any) -> None:
        '''Call every ``on_test_end``.'''
        if not self._callbacks:
            return
        views = tuple(_read_only(a) for a in point)
        for cb in self._callbacks:
            cb.on_test_end(solver, views, result)

    def tuning_begin(self, solver: Any) -> None:
        '''Call every ``on_tuning_begin``.'''
        for cb in self._callbacks:
            cb.on_tuning_begin(solver)

    def tuning_end(self, solver: Any) -> None:
        '''Call every ``on_tuning_end``.'''
        for cb in self._callbacks:
            cb.on_tuning_end(solver)
