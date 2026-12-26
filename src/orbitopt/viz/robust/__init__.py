"""The robust pair of the Optimize workbench (E16-09): uncertainty in, a verified and replayable pair out.

Two layers, so the logic is testable without a window:

* ``config``   -- Qt-free: the run spec folded into the E16-01 uncertainty
  section, schema-validated by the IR itself, and the solver its operators
  demand.
* ``studio``   -- the work: the deterministic-vs-robust solve pair, the
  common-random-number validation block, and the replayable experiment
  directory whose sealed halves are E15C-07 artifacts (strict JSON, re-graded
  on every load, refused when tampered).
* ``analysis`` -- Qt-free read models: histograms, CDFs, VaR/CVaR, the
  nominal-vs-robust Pareto pair, worst-case scenario rows, sensitivity
  attribution and verification badges, all derived from stored bytes.
* ``uncertainty_editor``, ``run_view`` -- the PySide6 form and the panels of a
  stored pair. ``viz.workbench.page`` holds both and runs the jobs.

Importing this package imports nothing heavy; the optimization and
uncertainty kernels load only when a job or a load runs.
"""
