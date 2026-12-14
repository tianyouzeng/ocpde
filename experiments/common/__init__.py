"""Experiment infrastructure shared by the suites.

* :mod:`driver`      -- :class:`~driver.SuiteDriver`, whose ``run_one`` is every
  suite's run pipeline, given the suite's hooks.
* :mod:`counts`      -- the count rules and status of the run records.
* :mod:`sweep`       -- the cartesian-product sweep engine: :class:`ExperimentSpec`,
  ``run_experiment``, one JSON per run named by its config hash, and an
  idempotent master-CSV rebuild from those JSONs.
* :mod:`config`      -- run-config hashing and option merging.
* :mod:`cli`         -- the ``run`` / ``figures`` / ``tables`` / ``all`` command line.
* :mod:`recorder`    -- the solver callback that books a run's costs, work per
  outer iteration and trace.
* :mod:`timing`      -- the timing windows and the reported ``t_solve_net_s``.
* :mod:`kkt`         -- the KKT metric of the unconstrained and control-constrained
  suites.
* :mod:`spatial`     -- their P1-triangle FEM data per mesh level.
* :mod:`errors`      -- L2 / H1 / Linf error norms for a discrete field.
* :mod:`serialize`   -- per-run JSON + flock-guarded master-CSV append.
* :mod:`provenance`  -- run metadata (git SHA, package versions, host).
* :mod:`latex`       -- LaTeX ``tabular`` cell formatting + emitter.
* :mod:`plotstyle`   -- matplotlib defaults + small plotting helpers.
* :mod:`loaders`     -- read a sweep's ``master.csv`` + per-run JSON back in.

A suite supplies its problem builders, solver factory, recorder, metrics and
the :class:`~driver.SuiteDriver` hooks.  Nothing here imports matplotlib at
module load time except :mod:`plotstyle`, so the run/sweep path stays
import-light.
"""
