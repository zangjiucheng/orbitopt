"""The E15-01 starter cases, registered into the experiment registry on import.

Nine models, nine independent references: steady 1-D conduction (closed-form
cubic), quadrature of sin (exact antiderivative), a manufactured Poisson solve
(exact sinusoid), a Hohmann metamodel (exact vis-viva), a mesh-refinement
fidelity ladder (closed-form conduction with a phase-shifted source), the
Ishigami function with its analytic Sobol indices (E15-07), the E15C-03
heterogeneous 2-D conduction ladder (manufactured closed-form field), and the
E15C-06 nonlinear radiative fin, whose reference is a shooting integration
independent of the model's finite-volume discretisation. Importing this package
registers all of them; ``orbitopt.science.cases()`` lists what is available.
"""

from __future__ import annotations

from . import fin_radiative, heat, heat2d, heat_phase, ishigami, orbital_j2, panel_nonlinear, poisson, quadrature, surrogate

__all__ = ["fin_radiative", "heat", "heat2d", "heat_phase", "ishigami", "orbital_j2", "panel_nonlinear", "poisson",
           "quadrature", "surrogate"]
