"""Experiment machinery: schema, single-run driver, catalog, and sweep runner.

* :mod:`record`  -- the CSV column schema + per-run config hashing.
* :mod:`driver`  -- the suite's :class:`~experiments.common.driver.SuiteDriver`
  hooks and ``run_one``.
* :mod:`catalog` -- the C1--C6 experiments declared as typed ``ExperimentSpec``s.
* :mod:`run`     -- wires the generic :mod:`experiments.common.sweep` engine to
  this suite's ``run_one`` + catalog (the CLI's run backend).
"""
