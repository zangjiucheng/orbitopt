"""The standardized spacecraft physical-property contract (E20-01).

Atmospheric drag and solar radiation pressure are *area-per-mass* effects:
their acceleration is only defined once the vehicle declares ``mass_kg``,
``reference_area_m2`` and the coefficient the model consumes (``drag_cd``
for drag, ``radiation_cr`` for SRP). Instead of every perturbation model
inventing its own dict keys, the contract standardizes one frozen record,
:class:`SpacecraftProperties`, validated at construction:

* mass and area must be finite and strictly positive (a zero-mass or
  zero-area vehicle makes every a/m force diverge or vanish);
* ``drag_cd`` / ``radiation_cr`` are optional at the *record* level (a
  pure-gravity stack never touches them) but must be physically in range
  when present, and a model that needs one fails closed via
  :meth:`SpacecraftProperties.require_drag_cd` /
  :meth:`SpacecraftProperties.require_radiation_cr` if the record omits it.

The plausible bands (0 < Cd ≤ 6, 0 < Cr ≤ 6) bound typos and unit errors
(a 10-mass-scale error or a coefficient read as a force) at the boundary,
which is where the contract puts its guards; inside the band nothing is
judged -- a ballute's Cd of 5 is legitimate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .errors import SpacecraftContractError

#: Inclusive upper bounds for the dimensionless coefficients; well above
#: any real spacecraft value (free-molecule Cd caps near 2.4 for rigid
#: bodies; Cr near 2 for full absorption+reflection) but below the values
#: a unit error produces.
MAX_PLAUSIBLE_CD = 6.0
MAX_PLAUSIBLE_CR = 6.0

#: Sanity ceiling on mass (kg) and area (m2): above these the record is a
#: unit error or a launch-vehicle stack, not a spacecraft force-model input.
MAX_PLAUSIBLE_MASS_KG = 1.0e6
MAX_PLAUSIBLE_AREA_M2 = 1.0e4


def _positive_bounded(value: object, name: str, upper: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise SpacecraftContractError(f"spacecraft {name}={value!r} is not a number") from None
    if not math.isfinite(value) or value <= 0.0:
        raise SpacecraftContractError(f"spacecraft {name}={value!r} must be finite and strictly positive")
    if value > upper:
        raise SpacecraftContractError(f"spacecraft {name}={value!r} exceeds the plausible ceiling {upper:g} "
                                      "(unit error? the contract validates at the boundary)")
    return value


@dataclass(frozen=True)
class SpacecraftProperties:
    """Mass, reference area and the optical/aerodynamic coefficients a
    perturbation model may need. Only ``mass_kg`` and ``reference_area_m2``
    are mandatory; coefficients are checked when present, demanded by the
    model that consumes them."""

    mass_kg: float
    reference_area_m2: float
    drag_cd: float | None = None
    radiation_cr: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "mass_kg", _positive_bounded(self.mass_kg, "mass_kg", MAX_PLAUSIBLE_MASS_KG))
        object.__setattr__(self, "reference_area_m2",
                           _positive_bounded(self.reference_area_m2, "reference_area_m2",
                                             MAX_PLAUSIBLE_AREA_M2))
        if self.drag_cd is not None:
            object.__setattr__(self, "drag_cd", _positive_bounded(self.drag_cd, "drag_cd", MAX_PLAUSIBLE_CD))
        if self.radiation_cr is not None:
            object.__setattr__(self, "radiation_cr",
                               _positive_bounded(self.radiation_cr, "radiation_cr", MAX_PLAUSIBLE_CR))

    def require_mass_kg(self) -> float:
        return self.mass_kg

    def require_reference_area_m2(self) -> float:
        return self.reference_area_m2

    def require_drag_cd(self, model_id: str) -> float:
        """The drag coefficient, or a fail-closed error naming the model."""
        if self.drag_cd is None:
            raise SpacecraftContractError(
                f"{model_id}: the spacecraft record carries no drag_cd; a drag model needs "
                "SpacecraftProperties(drag_cd=...)")
        return self.drag_cd

    def require_radiation_cr(self, model_id: str) -> float:
        """The radiation-pressure coefficient, or a fail-closed error."""
        if self.radiation_cr is None:
            raise SpacecraftContractError(
                f"{model_id}: the spacecraft record carries no radiation_cr; an SRP model needs "
                "SpacecraftProperties(radiation_cr=...)")
        return self.radiation_cr

    def to_dict(self) -> dict:
        return {"mass_kg": self.mass_kg, "reference_area_m2": self.reference_area_m2,
                "drag_cd": self.drag_cd, "radiation_cr": self.radiation_cr}

    @classmethod
    def from_dict(cls, doc: dict) -> "SpacecraftProperties":
        missing = [key for key in ("mass_kg", "reference_area_m2") if doc.get(key) is None]
        if missing:
            raise SpacecraftContractError(f"spacecraft document is missing {missing}")
        return cls(mass_kg=doc["mass_kg"], reference_area_m2=doc["reference_area_m2"],
                   drag_cd=doc.get("drag_cd"), radiation_cr=doc.get("radiation_cr"))
