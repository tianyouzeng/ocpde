"""Post-hoc measurements applied identically to every solver's output.

* :mod:`kkt`         -- the common state-box KKT metric (the library's
  ``KKTStopCritSCLinear``, the criterion the drivers stop on,
  with the multiplier recovered from the reported triple) plus the per-solver
  multiplier-measure readouts.
* :mod:`diagnostics` -- path finals (eps / sigma / beta), stage-failure counts
  and the splitting drivers' terminal primal--dual pair.
"""

from .kkt import measure_covector, state_kkt_result

__all__ = ["state_kkt_result", "measure_covector"]
