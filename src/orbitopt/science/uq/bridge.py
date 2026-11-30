"""Bridge between E15-07's input uncertainty and the E16-02 uncertainty registry.

E15-07 declares independent per-contract-input uncertainty in SI
(:class:`~orbitopt.science.uq.InputUncertainty`); the registry declares typed
random variables in their units. The two describe the same two distribution
kinds — uniform on a window and truncated normal on a window — so the bridge
is a unit-scale conversion and a rename, not a respecification:
:func:`registry_from_input_uncertainty` puts every input's distribution into a
registry as a variable in its declared unit (scaled by the unit grammar the
contract itself uses), and :func:`input_uncertainty_from_registry` reads one
back, recovering the SI numbers and the integer flags so
``propagate_direct``, ``sobol_sensitivity`` and the rest of the E15-07
machinery consume registry-declared uncertainty unchanged.

Round-tripping an ``InputUncertainty`` through the registry restores every
number within one part in 1e-12 (the SI<->declared scale is a float
multiply/divide pair), and the E15-07 test holds a sampled propagation to that
identity.
"""

from __future__ import annotations

import math

from orbitopt.optimization.units import parse_unit
from orbitopt.uncertainty import (RandomVariable, TruncatedNormal, UncertaintyError, UncertaintyRegistry,
                                       Uniform)
from .distributions import InputDistribution, InputUncertainty

_BRIDGE_KINDS = ("uniform", "truncated-normal")
"""The E15-07 kinds the bridge can carry, matching ``DISTRIBUTION_KINDS``."""


def registry_from_input_uncertainty(uncertainty: InputUncertainty) -> UncertaintyRegistry:
    """Every input distribution of ``uncertainty`` as a registry variable in its own unit.

    The SI bounds in the E15-07 specification are divided by the unit's IR
    scale, so the registry entry reads in the unit the contract declares. An
    integral input keeps its integer flag and its window as hard support;
    its rounding stays with ``conform_rows`` at evaluation time, exactly as
    in the E15-07 pipeline.
    """
    registry = UncertaintyRegistry()
    for dist, is_integer in zip(uncertainty.distributions, uncertainty.integer):
        if dist.kind not in _BRIDGE_KINDS:
            raise UncertaintyError(f"input {dist.name}: kind {dist.kind!r} cannot cross the bridge; the "
                                   f"E15-07 spec carries {list(_BRIDGE_KINDS)}")
        scale = parse_unit(dist.unit).scale
        lower_si, upper_si = dist.lower_si, dist.upper_si
        if dist.kind == "uniform":
            distribution = Uniform(lower=dist.lower_si / scale, upper=dist.upper_si / scale)
        else:
            distribution = TruncatedNormal(mu=dist.mean_si / scale, sigma=dist.sd_si / scale,
                                           lower=lower_si / scale, upper=upper_si / scale)
        registry.register_variable(RandomVariable(name=dist.name, unit=dist.unit, distribution=distribution,
                                                  lower=lower_si / scale, upper=upper_si / scale,
                                                  integer=bool(is_integer)))
    return registry


def input_uncertainty_from_registry(registry: UncertaintyRegistry, model_id: str,
                                    names: list[str] | None = None) -> InputUncertainty:
    """An :class:`InputUncertainty` for ``model_id`` from registry variables, in SI.

    Only scalar uniform and truncated-normal variables cross (the E15-07
    vocabulary); the integer flags come from the variables' typing, and
    ``names`` — defaulting to the registry's registration order — pins the
    input order the propagation studies expect.
    """
    names = list(registry.variable_names()) if names is None else list(names)
    distributions, integer = [], []
    for name in names:
        variable = registry.variable(name)
        dist = variable.distribution
        if variable.dimension != 1 or not isinstance(dist, (Uniform, TruncatedNormal)):
            raise UncertaintyError(f"input {name}: {dist.kind} is not a scalar uniform or truncated normal, "
                                   f"so it cannot become an InputDistribution")
        lower, upper = variable.support_bounds
        if not (math.isfinite(lower[0]) and math.isfinite(upper[0])):
            raise UncertaintyError(f"input {name}: the E15-07 spec needs a bounded window, got support "
                                   f"[{lower[0]}, {upper[0]}]")
        scale = parse_unit(variable.unit[0]).scale
        if isinstance(dist, Uniform):
            distributions.append(InputDistribution(name, variable.unit[0], "uniform", lower[0] * scale,
                                                   upper[0] * scale))
        else:
            distributions.append(InputDistribution(name, variable.unit[0], "truncated-normal",
                                                   lower[0] * scale, upper[0] * scale,
                                                   dist.mu * scale, dist.sigma * scale))
        integer.append(variable.integer)
    return InputUncertainty(model_id=model_id, distributions=tuple(distributions), integer=tuple(integer))
