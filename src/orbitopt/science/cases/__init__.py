"""The E15-01 starter cases, registered into the experiment registry on import.

Four models, four independent references: steady 1-D conduction (closed-form
cubic), quadrature of sin (exact antiderivative), a manufactured Poisson solve
(exact sinusoid), and a Hohmann metamodel (exact vis-viva). Importing this
package registers all of them; ``orbitopt.science.cases()`` lists what is
available.
"""

from __future__ import annotations

from . import heat, poisson, quadrature, surrogate

__all__ = ["heat", "poisson", "quadrature", "surrogate"]
