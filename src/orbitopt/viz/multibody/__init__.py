"""Mission Control's Multi-body Science Workspace (E17-09): CR3BP in, evidence out.

Three layers, so the logic is testable without a window, mirroring
:mod:`orbitopt.viz.robust`:

* ``config``   -- Qt-free: the study spec (preset or custom CR3BP system,
  initial state, propagation window, integration tolerances, Hill-grid and
  Poincare and orbit-family options) validated at the boundary, and the
  :class:`~orbitopt.astro.multibody.MultiBodySystem` it resolves to.
* ``families`` -- Qt-free: the planar Lyapunov family around a collinear
  libration point -- differential correction with the variational STM,
  amplitude continuation, and the monodromy stability indices.
* ``study``    -- the work: one propagation, the Lagrange/Hill analysis,
  the zero-velocity curves, the Poincare section and the orbit family,
  sealed as E17-01 contract artifacts inside a strict-JSON (E15C-07)
  study directory that replays deterministically and re-verifies on load.
* ``analysis`` -- Qt-free read models: the frame-switch series (synodic /
  inertial) and the derived series the panels render from stored bytes.
* ``workspace`` -- the PySide6 page that renders a stored study and runs
  the jobs on a background thread.

Importing this package imports nothing heavy; the integrator, the scipy
stack and the contract schema load only when a study or a load runs.
"""
