"""Opt-in per-iteration histories for the OCPDE solvers.

A solver constructed with ``record_history=True`` allocates an
:class:`IterationHistory` and appends one :class:`IterationRecord` per
iteration; with the flag off (the default) nothing is allocated and the solver
behaves identically.  :meth:`IterationHistory.to_dict` gives a JSON-serialisable
form of the whole trace.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

DiagnosticMetaValue = bool | str | None


def _as_meta_value(value: Any) -> DiagnosticMetaValue:
    """Coerce one ``meta`` entry into a JSON-native scalar.

    Drivers forward values they do not control (e.g. backend attributes read
    with ``getattr``), so a ``numpy.bool_`` / ``numpy.str_`` would otherwise
    only surface as a ``TypeError`` from ``json.dumps``.
    """
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value)


__all__ = [
    "IterationRecord",
    "IterationHistory",
]


@dataclass
class IterationRecord:
    """One outer-iteration snapshot.

    ``iter`` 0 is the initial iterate; ``t_s`` counts wall-clock seconds from
    the start of ``solve()``.  ``merit`` is the solver's natural
    per-iteration merit: the (Hilbert-space) gradient norm ``||g_k||`` for the
    line-search solvers, the (preconditioned) inner residual norm for Krylov
    solvers (CG / MINRES).  ``aux`` holds additional scalars (e.g. ``phi``,
    ``rho``, ``||u||``, cumulative solve counts) and ``meta`` JSON-safe
    non-numeric stage metadata (convergence flags, warm-start labels, warning
    reasons).
    """

    iter: int
    t_s: float
    merit: float
    aux: dict[str, float] = field(default_factory=dict)
    meta: dict[str, DiagnosticMetaValue] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "iter": int(self.iter),
            "t_s": float(self.t_s),
            "merit": float(self.merit),
            "aux": {k: float(v) for k, v in self.aux.items()},
            "meta": {k: _as_meta_value(v) for k, v in self.meta.items()},
        }


@dataclass
class IterationHistory:
    """Full per-run history plus aggregate counters.

    The per-iteration ``records`` carry the convergence curve; the
    scalar counters summarise the dominant costs.  ``kkt_residual_trace`` is
    an optional, sparsely-sampled record of the true KKT residual blocks
    ``(iter, r_y, r_u, r_p)`` for solvers where sampling it requires an
    extra forward/adjoint solve.
    """

    records: list[IterationRecord] = field(default_factory=list)
    t_setup_s: float = 0.0
    t_solve_s: float = 0.0
    n_state_solves: int = 0
    n_adjoint_solves: int = 0
    n_phi_evals: int = 0
    n_grad_evals: int = 0
    n_kkt_extra_solves: int = 0
    kkt_residual_trace: list[tuple[int, float, float, float]] = field(
        default_factory=list
    )
    stop_reason: str = ""

    def add(
        self,
        iteration: int,
        t_s: float,
        merit: float,
        *,
        meta: Optional[dict[str, DiagnosticMetaValue]] = None,
        **aux: float,
    ) -> None:
        """Append a new :class:`IterationRecord`."""
        self.records.append(
            IterationRecord(iter=int(iteration), t_s=float(t_s),
                            merit=float(merit), aux=dict(aux),
                            meta=dict(meta or {}))
        )

    @property
    def n_records(self) -> int:
        return len(self.records)

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_setup_s": float(self.t_setup_s),
            "t_solve_s": float(self.t_solve_s),
            "n_state_solves": int(self.n_state_solves),
            "n_adjoint_solves": int(self.n_adjoint_solves),
            "n_phi_evals": int(self.n_phi_evals),
            "n_grad_evals": int(self.n_grad_evals),
            "n_kkt_extra_solves": int(self.n_kkt_extra_solves),
            "stop_reason": str(self.stop_reason),
            "records": [r.to_dict() for r in self.records],
            "kkt_residual_trace": [
                [int(it), float(ry), float(ru), float(rp)]
                for (it, ry, ru, rp) in self.kkt_residual_trace
            ],
        }
