"""The E15-01 starter cases, registered into the experiment registry on import.

Five models, five independent references: steady 1-D conduction (closed-form
cubic), quadrature of sin (exact antiderivative), a manufactured Poisson solve
(exact sinusoid), a Hohmann metamodel (exact vis-viva), and a mesh-refinement
fidelity ladder (closed-form conduction with a phase-shifted source). Importing
this package registers all of them; ``orbitopt.science.cases()`` lists what is
available.
"""

from __future__ import annotations

from . import heat, heat_phase, poisson, quadrature, surrogate

__all__ = ["heat", "heat_phase", "poisson", "quadrature", "surrogate"]
