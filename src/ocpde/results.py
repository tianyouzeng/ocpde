from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from .spacetime.layout import SpaceTimeLayout


@dataclass
class SolverResult:
    """Container for the output of an iterative OC solver.

    ``state`` and ``adjoint`` live on the free DOFs; ``control`` and the box
    ``multiplier`` are concatenated over the control blocks
    ``[u_1; ...; u_K]`` (an empty ``control_block_sizes`` means a single
    block).  ``rel_err`` is the relative M-norm error against a reference
    solution (``inf`` without one), and ``converged`` is ``None`` when the
    solver's status was not supplied.  ``layout``, set for parabolic problems
    only, enables the structured ``state_grid`` / ``control_grid`` accessors.
    """
    state: np.ndarray
    control: np.ndarray
    adjoint: np.ndarray
    multiplier: np.ndarray
    n_iter: int
    rel_err: float
    converged: Optional[bool]
    control_block_sizes: tuple = field(default_factory=tuple)
    layout: "Optional[SpaceTimeLayout]" = None

    def split_control(self) -> list[np.ndarray]:
        '''Split the concatenated control vector back into per-block pieces.'''
        return self._split(self.control)

    def split_multiplier(self) -> list[np.ndarray]:
        '''Split the concatenated multiplier vector back into per-block pieces.'''
        return self._split(self.multiplier)

    def _split(self, vec: np.ndarray) -> list[np.ndarray]:
        v = np.asarray(vec).reshape(-1)
        if not self.control_block_sizes:
            return [v]
        out: list[np.ndarray] = []
        offset = 0
        for n_c_k in self.control_block_sizes:
            out.append(v[offset:offset + n_c_k])
            offset += n_c_k
        return out

    # ------------------------------------------------------------------
    # Structured (time x space) accessors -- parabolic problems only
    # ------------------------------------------------------------------
    def state_grid(self) -> Optional[np.ndarray]:
        '''State reshaped to ``(n_t, n_space)``; ``None`` without a layout.'''
        if self.layout is None:
            return None
        return self.layout.state_to_grid(self.state)

    def adjoint_grid(self) -> Optional[np.ndarray]:
        '''Adjoint reshaped to ``(n_t, n_space)``; ``None`` without a layout.'''
        if self.layout is None:
            return None
        return self.layout.state_to_grid(self.adjoint)

    def control_grid(self, k: int = 0) -> Optional[np.ndarray]:
        '''Control block ``k`` reshaped to ``(n_t, m_k)``; ``None`` w/o layout.'''
        if self.layout is None:
            return None
        return self.layout.control(self.control, k)

    def control_at(self, k: int, n: int) -> Optional[np.ndarray]:
        '''Control block ``k`` at slab ``n``; ``None`` without a layout.'''
        if self.layout is None:
            return None
        return self.layout.control_at(self.control, k, n)

    @classmethod
    def from_flat(
        cls,
        sol: np.ndarray,
        problem,
        layout: "Optional[SpaceTimeLayout]" = None,
        *,
        n_iter: int = 0,
        rel_err: float = float("inf"),
        converged: Optional[bool] = None,
        multiplier: "Optional[np.ndarray]" = None,
    ) -> "SolverResult":
        '''Attach structure to a flat solver iterate ``[y, u, p(, lam)]``.

        Splits the concatenated solver output using ``problem.pde`` sizes and
        wraps it in a :class:`SolverResult`, optionally carrying ``layout`` so
        the structured accessors become available.  ``converged`` stays
        ``None`` unless the caller passes the solver's status, e.g.
        ``converged=solver.converged``.
        '''
        v = np.asarray(sol).reshape(-1)
        n_y = int(problem.pde.num_state_dof)
        n_u = int(problem.pde.num_control_dof)
        y = v[:n_y]
        u = v[n_y:n_y + n_u]
        p = v[n_y + n_u:2 * n_y + n_u]
        if multiplier is None:
            lam = v[2 * n_y + n_u:] if v.shape[0] >= 2 * n_y + 2 * n_u \
                else np.zeros(n_u, dtype=np.float64)
        else:
            lam = np.asarray(multiplier).reshape(-1)
        return cls(
            state=y,
            control=u,
            adjoint=p,
            multiplier=lam,
            n_iter=n_iter,
            rel_err=rel_err,
            converged=converged,
            control_block_sizes=tuple(problem.pde.control_block_sizes),
            layout=layout,
        )

